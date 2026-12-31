// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical `DHSLAB02` Layer SuperSlab serializer/deserializer, $O(1)$ zero-alloc `ExpertSubSlice`
//! / `PleLookupPort` / `DeltaNetFooterSummary` reader, reader-refcounted `EpochSlabStore` hot-swap,
//! `L3SentinelBudgeter`, `KvPrefixRing`, and `ElasticPoolController`.
//!
//! 100% safe Rust (`0` `unsafe` in this module; single-format `DHSLAB02` SSOT).

use core::fmt;
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock, RwLockReadGuard};

use saebyeok_contract::{
    crc32c, encode_q16, validate_layer_superslab_metadata, validate_superslab_descriptors,
    validate_superslab_image, DeltaNetFooterSummary, ElasticHugePagePolicy, ExpertSubSlice,
    HugePagePoolMode, LayerSuperSlabDescriptor, ModelTopologySpec, PsiSample, SlabValidationError,
    SuperSlabHeader, WeightQuantKind, DEFAULT_PLE_SLOT_BYTES, DELTANET_FOOTER_SIZE,
    EXPERT_SUBSLICE_SIZE, LAYER_SUPERSLAB_DESCRIPTOR_SIZE, MAX_EXPERTS_PER_LAYER, MAX_LAYERS,
    MAX_PLE_SLOT_BYTES, QUANT_FORMAT_IQ4_XS_4_25B, QUANT_FORMAT_Q4_K_4_50B, QUANT_FORMAT_VQ_1_65B,
    SUBSLICE_ALIGN_BYTES, SUPERSLAB_ALIGN_BYTES, SUPERSLAB_HEADER_SIZE,
};
use saebyeok_core::l3_budget_clamp;

use crate::aligned_arena::{
    default_physical_p_core_worker_count, recommended_linux_slab_warm_budget_bytes, AlignedArena,
    ArenaError, ReadOnlyFileMmap, CACHELINE_ALIGN, HUGEPAGE_ALIGN,
};

/// Errors produced by `DHSLAB02` serialization, loading, epoch hot-swap, L3 budget, or KV ring ops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlabStoreError {
    Validation(SlabValidationError),
    Arena(ArenaError),
    Io(String),
    ImageTooShort { got: usize, min: usize },
    PayloadEmptyOrUnaligned { layer: usize, expert_id: u32, len: usize },
    PleDataExceedsSlot { layer: usize, len: usize, slot_bytes: u32 },
    ExpertIdExceedsLayerTable { layer: usize, expert_id: u32, experts_per_layer: u32 },
    DuplicateExpertId { layer: usize, expert_id: u32 },
    TooManyLayers { count: usize, max: u32 },
    InvalidLayerTableConfig { experts_per_layer: u32, ple_slot_bytes: u32 },
    KvRingCapacityZero,
    KvPayloadTooLarge { len: usize, slot_capacity: usize },
    HotSwapReadersBusy { active_readers: u32 },
    LayerRelativeOffsetOverflow { layer: usize, field: &'static str, value: u64 },
    LockPoisoned,
}

impl fmt::Display for SlabStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(e) => write!(f, "DHSLAB02 validation error: {e}"),
            Self::Arena(e) => write!(f, "arena error: {e}"),
            Self::Io(msg) => write!(f, "DHSLAB02 I/O error: {msg}"),
            Self::ImageTooShort { got, min } => {
                write!(f, "DHSLAB02 image too short ({got} < {min} bytes)")
            }
            Self::PayloadEmptyOrUnaligned { layer, expert_id, len } => {
                write!(
                    f,
                    "layer[{layer}] expert {expert_id} payload len {len} must be > 0 and multiple of {SUBSLICE_ALIGN_BYTES}"
                )
            }
            Self::PleDataExceedsSlot { layer, len, slot_bytes } => {
                write!(
                    f,
                    "layer[{layer}] PLE payload {len} B exceeds ple_slot_bytes {slot_bytes} B"
                )
            }
            Self::ExpertIdExceedsLayerTable { layer, expert_id, experts_per_layer } => {
                write!(
                    f,
                    "layer[{layer}] expert_id {expert_id} >= experts_per_layer ({experts_per_layer})"
                )
            }
            Self::DuplicateExpertId { layer, expert_id } => {
                write!(f, "layer[{layer}] duplicate cold expert_id {expert_id}")
            }
            Self::TooManyLayers { count, max } => {
                write!(f, "layer count {count} exceeds MAX_LAYERS ({max})")
            }
            Self::InvalidLayerTableConfig { experts_per_layer, ple_slot_bytes } => {
                write!(
                    f,
                    "invalid DHSLAB02 table config (experts_per_layer={experts_per_layer}, ple_slot_bytes={ple_slot_bytes})"
                )
            }
            Self::KvRingCapacityZero => {
                write!(f, "KV prefix ring requires non-zero slots and slot size")
            }
            Self::KvPayloadTooLarge { len, slot_capacity } => {
                write!(f, "KV payload {len} B exceeds slot capacity {slot_capacity} B")
            }
            Self::HotSwapReadersBusy { active_readers } => {
                write!(f, "cannot reclaim old slab generation: {active_readers} reader(s) active")
            }
            Self::LayerRelativeOffsetOverflow { layer, field, value } => {
                write!(f, "layer[{layer}] {field} ({value}) exceeds u32::MAX")
            }
            Self::LockPoisoned => write!(f, "epoch slab store lock poisoned"),
        }
    }
}

impl std::error::Error for SlabStoreError {}

impl From<SlabValidationError> for SlabStoreError {
    fn from(value: SlabValidationError) -> Self {
        Self::Validation(value)
    }
}

impl From<ArenaError> for SlabStoreError {
    fn from(value: ArenaError) -> Self {
        Self::Arena(value)
    }
}

/// Cold expert payload slice inside a single layer's `DHSLAB02` SuperSlab build specification.
#[derive(Debug, Clone, Copy)]
pub struct ColdExpertBuildEntry<'a> {
    pub expert_id: u32,
    pub rows: u32,
    pub cols: u32,
    pub quant_format: u16,
    pub flags: u16,
    pub codebook_crc32c: u32,
    /// Raw payload bytes (automatically padded up to `64 B` cacheline boundary on serialization).
    pub payload: &'a [u8],
}

impl<'a> ColdExpertBuildEntry<'a> {
    #[must_use]
    pub const fn vq165(expert_id: u32, rows: u32, cols: u32, payload: &'a [u8]) -> Self {
        Self {
            expert_id,
            rows,
            cols,
            quant_format: QUANT_FORMAT_VQ_1_65B,
            flags: 0,
            codebook_crc32c: 0,
            payload,
        }
    }

    /// Construct a canonical `DHSLAB02` cold expert entry carrying a `Q4FF` `IQ4_XS` (`4.25 bpw`) payload.
    #[must_use]
    pub const fn iq4_xs(
        expert_id: u32,
        rows: u32,
        cols: u32,
        payload_crc32c: u32,
        payload: &'a [u8],
    ) -> Self {
        Self {
            expert_id,
            rows,
            cols,
            quant_format: QUANT_FORMAT_IQ4_XS_4_25B,
            flags: 0,
            codebook_crc32c: payload_crc32c,
            payload,
        }
    }

    /// Construct a canonical `DHSLAB02` cold expert entry carrying a `Q4FF` `Q4_K` (`4.50 bpw`) payload.
    #[must_use]
    pub const fn q4_k(
        expert_id: u32,
        rows: u32,
        cols: u32,
        payload_crc32c: u32,
        payload: &'a [u8],
    ) -> Self {
        Self {
            expert_id,
            rows,
            cols,
            quant_format: QUANT_FORMAT_Q4_K_4_50B,
            flags: 0,
            codebook_crc32c: payload_crc32c,
            payload,
        }
    }
}

/// One layer's SuperSlab build specification (`ExpertSubSlice` cold experts + `PleLookupPort` + `DeltaNet` digest).
#[derive(Debug, Clone, Copy)]
pub struct LayerSuperSlabBuildEntry<'a> {
    pub is_deltanet_layer: bool,
    pub state_sequence_pos: u64,
    pub recurrent_state_sha256: [u8; 32],
    pub l2_norm_q16: u32,
    pub boundary_deviation_q16: u32,
    pub cold_experts: &'a [ColdExpertBuildEntry<'a>],
    pub ple_data: &'a [u8],
}

impl<'a> LayerSuperSlabBuildEntry<'a> {
    #[must_use]
    pub const fn new(
        is_deltanet_layer: bool,
        cold_experts: &'a [ColdExpertBuildEntry<'a>],
    ) -> Self {
        Self {
            is_deltanet_layer,
            state_sequence_pos: 0,
            recurrent_state_sha256: [0u8; 32],
            l2_norm_q16: 0,
            boundary_deviation_q16: 0,
            cold_experts,
            ple_data: &[],
        }
    }
}

const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + (align - 1)) & !(align - 1)
}

/// Serialize `layers` into a canonical `2 MiB`-aligned `DHSLAB02` image using default model topology.
pub fn serialize_dhslab02(
    layers: &[LayerSuperSlabBuildEntry<'_>],
    experts_per_layer: u32,
    ple_slot_bytes: u32,
    expert_cohesion_rho: f64,
    flags: u32,
) -> Result<AlignedArena, SlabStoreError> {
    serialize_dhslab02_with_topology(
        layers,
        experts_per_layer,
        ple_slot_bytes,
        expert_cohesion_rho,
        flags,
        ModelTopologySpec::default_for_experts(experts_per_layer),
    )
}

/// Serialize `layers` into a canonical `2 MiB`-aligned `DHSLAB02` image with explicit dynamic [`ModelTopologySpec`].
pub fn serialize_dhslab02_with_topology(
    layers: &[LayerSuperSlabBuildEntry<'_>],
    experts_per_layer: u32,
    ple_slot_bytes: u32,
    expert_cohesion_rho: f64,
    flags: u32,
    topology: ModelTopologySpec,
) -> Result<AlignedArena, SlabStoreError> {
    if layers.len() > MAX_LAYERS as usize {
        return Err(SlabStoreError::TooManyLayers {
            count: layers.len(),
            max: MAX_LAYERS,
        });
    }
    if experts_per_layer == 0
        || experts_per_layer > MAX_EXPERTS_PER_LAYER
        || ple_slot_bytes > MAX_PLE_SLOT_BYTES
        || u64::from(ple_slot_bytes) % SUBSLICE_ALIGN_BYTES != 0
    {
        return Err(SlabStoreError::InvalidLayerTableConfig {
            experts_per_layer,
            ple_slot_bytes,
        });
    }

    let raw_table_bytes = u64::from(experts_per_layer) * (EXPERT_SUBSLICE_SIZE as u64);
    let aligned_table_bytes = align_up_u64(raw_table_bytes, SUBSLICE_ALIGN_BYTES);
    let ple_bytes_u64 = u64::from(ple_slot_bytes);

    let metadata_end =
        (SUPERSLAB_HEADER_SIZE + layers.len() * LAYER_SUPERSLAB_DESCRIPTOR_SIZE) as u64;
    let mut cursor = align_up_u64(metadata_end.max(SUPERSLAB_ALIGN_BYTES), SUPERSLAB_ALIGN_BYTES);
    let mut layer_descs = Vec::with_capacity(layers.len());
    let mut deltanet_count: u16 = 0;

    for (layer_idx, layer) in layers.iter().enumerate() {
        if layer.is_deltanet_layer {
            deltanet_count = deltanet_count.saturating_add(1);
        }
        if layer.ple_data.len() > ple_slot_bytes as usize {
            return Err(SlabStoreError::PleDataExceedsSlot {
                layer: layer_idx,
                len: layer.ple_data.len(),
                slot_bytes: ple_slot_bytes,
            });
        }

        let mut seen = vec![false; experts_per_layer as usize];
        let mut rel_cursor = aligned_table_bytes;
        for ce in layer.cold_experts {
            if ce.expert_id >= experts_per_layer {
                return Err(SlabStoreError::ExpertIdExceedsLayerTable {
                    layer: layer_idx,
                    expert_id: ce.expert_id,
                    experts_per_layer,
                });
            }
            if seen[ce.expert_id as usize] {
                return Err(SlabStoreError::DuplicateExpertId {
                    layer: layer_idx,
                    expert_id: ce.expert_id,
                });
            }
            seen[ce.expert_id as usize] = true;
            if ce.payload.is_empty() {
                return Err(SlabStoreError::PayloadEmptyOrUnaligned {
                    layer: layer_idx,
                    expert_id: ce.expert_id,
                    len: 0,
                });
            }
            let padded_len = align_up_u64(ce.payload.len() as u64, SUBSLICE_ALIGN_BYTES);
            rel_cursor += padded_len;
        }

        let ple_offset_rel = rel_cursor;
        let footer_offset_rel = ple_offset_rel + ple_bytes_u64;
        let layer_span_bytes = footer_offset_rel + (DELTANET_FOOTER_SIZE as u64);

        let ple_offset_rel_u32 = u32::try_from(ple_offset_rel).map_err(|_| {
            SlabStoreError::LayerRelativeOffsetOverflow {
                layer: layer_idx,
                field: "ple_offset_rel",
                value: ple_offset_rel,
            }
        })?;
        let footer_offset_rel_u32 = u32::try_from(footer_offset_rel).map_err(|_| {
            SlabStoreError::LayerRelativeOffsetOverflow {
                layer: layer_idx,
                field: "footer_offset_rel",
                value: footer_offset_rel,
            }
        })?;

        let layer_offset = align_up_u64(cursor, SUPERSLAB_ALIGN_BYTES);
        layer_descs.push(LayerSuperSlabDescriptor::new(
            layer_offset,
            layer_span_bytes,
            layer_idx as u32,
            layer.cold_experts.len() as u32,
            ple_offset_rel_u32,
            footer_offset_rel_u32,
        ));
        cursor = align_up_u64(layer_offset + layer_span_bytes, SUPERSLAB_ALIGN_BYTES);
    }

    let total_len = if layers.is_empty() {
        align_up_u64(metadata_end, SUBSLICE_ALIGN_BYTES) as usize
    } else {
        let last = layer_descs[layer_descs.len() - 1];
        align_up_u64(last.layer_offset + last.layer_span_bytes, SUPERSLAB_ALIGN_BYTES) as usize
    };

    let header = SuperSlabHeader::with_topology(
        layers.len() as u32,
        experts_per_layer,
        ple_slot_bytes,
        encode_q16(expert_cohesion_rho),
        deltanet_count,
        flags,
        topology,
    );

    let mut arena = AlignedArena::new_hugepage_aligned(total_len)?;
    arena.copy_from_slice_at(0, &header.to_le_bytes())?;
    for (i, ld) in layer_descs.iter().enumerate() {
        let off = SUPERSLAB_HEADER_SIZE + i * LAYER_SUPERSLAB_DESCRIPTOR_SIZE;
        arena.copy_from_slice_at(off, &ld.to_le_bytes())?;
    }

    for (layer_idx, (layer, ld)) in layers.iter().zip(layer_descs.iter()).enumerate() {
        let base = ld.layer_offset as usize;

        // Initialize all ExpertSubSlice entries as GPU-hot placeholders first.
        for eid in 0..experts_per_layer {
            let ph = ExpertSubSlice::hot_vram_placeholder(eid);
            let t_off = base + (eid as usize) * EXPERT_SUBSLICE_SIZE;
            arena.copy_from_slice_at(t_off, &ph.to_le_bytes())?;
        }

        // Write 64B-aligned cold expert payloads + direct-indexed ExpertSubSlice records.
        let mut rel_cursor = aligned_table_bytes;
        for ce in layer.cold_experts {
            let padded_len = align_up_u64(ce.payload.len() as u64, SUBSLICE_ALIGN_BYTES);
            let abs_start = base + (rel_cursor as usize);
            let abs_end = abs_start + (padded_len as usize);
            arena.copy_from_slice_at(abs_start, ce.payload)?;
            let sub_crc = crc32c(&arena.as_slice()[abs_start..abs_end]);

            let sub = ExpertSubSlice::new_cold(
                (rel_cursor / SUBSLICE_ALIGN_BYTES) as u32,
                (padded_len / SUBSLICE_ALIGN_BYTES) as u32,
                ce.expert_id,
                ce.rows,
                ce.cols,
                sub_crc,
                ce.quant_format,
                ce.flags,
                ce.codebook_crc32c,
            );
            let t_off = base + (ce.expert_id as usize) * EXPERT_SUBSLICE_SIZE;
            arena.copy_from_slice_at(t_off, &sub.to_le_bytes())?;
            rel_cursor += padded_len;
        }

        // Populate PleLookupPort slot if initial landmark data provided.
        if !layer.ple_data.is_empty() {
            arena.copy_from_slice_at(base + (ld.ple_offset_rel as usize), layer.ple_data)?;
        }

        // Populate DeltaNetFooterSummary and compute full layer_crc32c.
        let footer_abs = base + (ld.footer_offset_rel as usize);
        let mut footer = DeltaNetFooterSummary::new(
            layer.state_sequence_pos,
            layer_idx as u32,
            layer.is_deltanet_layer,
            layer.recurrent_state_sha256,
            layer.l2_norm_q16,
            layer.boundary_deviation_q16,
        );
        arena.copy_from_slice_at(footer_abs, &footer.to_le_bytes())?;
        footer.layer_crc32c = crc32c(&arena.as_slice()[base..footer_abs + 56]);
        arena.copy_from_slice_at(footer_abs, &footer.to_le_bytes())?;
    }

    validate_superslab_image(arena.as_slice(), &header, &layer_descs)?;
    Ok(arena)
}

/// Convenience helper building a single-layer `DHSLAB02` SuperSlab with default `640 KiB` PLE slot
/// (or compact `ple_slot_bytes` for unit tests).
pub fn serialize_single_layer_dhslab02(
    cold_experts: &[ColdExpertBuildEntry<'_>],
    experts_per_layer: u32,
    ple_slot_bytes: u32,
    expert_cohesion_rho: f64,
) -> Result<AlignedArena, SlabStoreError> {
    let layer = LayerSuperSlabBuildEntry::new(true, cold_experts);
    serialize_dhslab02(
        &[layer],
        experts_per_layer,
        ple_slot_bytes,
        expert_cohesion_rho,
        0,
    )
}

/// Minimum `DHSLAB02` image byte size (`4 MiB`) above which multi-layer SuperSlab CRC32C auditing
/// scales across physical P-core worker threads via `std::thread::scope`.
const PARALLEL_SUPERSLAB_CRC_MIN_BYTES: usize = 4 * 1024 * 1024;

fn validate_one_layer_superslab_crc(
    layer_idx: usize,
    image: &[u8],
    header: &SuperSlabHeader,
    l: &LayerSuperSlabDescriptor,
) -> Result<(), SlabValidationError> {
    let base = l.layer_offset as usize;
    let span = l.layer_span_bytes as usize;
    let layer_bytes = &image[base..base + span];

    let intervals = validate_layer_superslab_metadata(layer_idx, header, l, layer_bytes)?;
    for &(start_rel, end_rel, slot) in &intervals {
        let entry_off = slot * EXPERT_SUBSLICE_SIZE;
        let sub_buf: &[u8; EXPERT_SUBSLICE_SIZE] = layer_bytes
            [entry_off..entry_off + EXPERT_SUBSLICE_SIZE]
            .try_into()
            .expect("exact ExpertSubSlice bytes");
        let sub = ExpertSubSlice::from_le_bytes(sub_buf);
        let actual_sub_crc = crc32c(&layer_bytes[start_rel as usize..end_rel as usize]);
        if actual_sub_crc != sub.sub_crc32c {
            return Err(SlabValidationError::SubSliceCrcMismatch {
                layer: layer_idx,
                expert_id: sub.expert_id,
                expected: sub.sub_crc32c,
                actual: actual_sub_crc,
            });
        }
    }

    let f_off = l.footer_offset_rel as usize;
    let f_buf: &[u8; DELTANET_FOOTER_SIZE] = layer_bytes[f_off..f_off + DELTANET_FOOTER_SIZE]
        .try_into()
        .expect("exact DeltaNetFooterSummary slice");
    let footer = DeltaNetFooterSummary::from_le_bytes(f_buf);
    let actual_layer_crc = crc32c(&layer_bytes[..f_off + 56]);
    if actual_layer_crc != footer.layer_crc32c {
        return Err(SlabValidationError::LayerCrcMismatch {
            layer: layer_idx,
            expected: footer.layer_crc32c,
            actual: actual_layer_crc,
        });
    }

    Ok(())
}

/// Deserialize and fully audit a `DHSLAB02` SuperSlab image (header, `2 MiB` layer bounds,
/// `64 B` sub-slices, `Post-Attn(40) MoE(40)` zero-drift placement, sub-slice & layer CRC32Cs).
///
/// `[C-OPT-2]` Parallelizes per-layer SuperSlab CRC32C verification across up to `8` physical
/// P-cores (`std::thread::scope`) for multi-layer slabs `>= 4 MiB`, preserving deterministic
/// lowest-layer error reporting identical to sequential [`validate_superslab_image`].
pub fn deserialize_dhslab02(
    bytes: &[u8],
) -> Result<(SuperSlabHeader, Vec<LayerSuperSlabDescriptor>), SlabStoreError> {
    if bytes.len() < SUPERSLAB_HEADER_SIZE {
        return Err(SlabStoreError::ImageTooShort {
            got: bytes.len(),
            min: SUPERSLAB_HEADER_SIZE,
        });
    }
    let mut hdr_buf = [0u8; SUPERSLAB_HEADER_SIZE];
    hdr_buf.copy_from_slice(&bytes[..SUPERSLAB_HEADER_SIZE]);
    let header = SuperSlabHeader::from_le_bytes(&hdr_buf);

    if header.layer_count > MAX_LAYERS {
        return Err(SlabStoreError::Validation(SlabValidationError::TooManyLayers {
            count: header.layer_count,
            max: MAX_LAYERS,
        }));
    }

    let desc_end =
        SUPERSLAB_HEADER_SIZE + (header.layer_count as usize) * LAYER_SUPERSLAB_DESCRIPTOR_SIZE;
    if bytes.len() < desc_end {
        return Err(SlabStoreError::ImageTooShort {
            got: bytes.len(),
            min: desc_end,
        });
    }

    let mut layers = Vec::with_capacity(header.layer_count as usize);
    for i in 0..(header.layer_count as usize) {
        let start = SUPERSLAB_HEADER_SIZE + i * LAYER_SUPERSLAB_DESCRIPTOR_SIZE;
        let mut buf = [0u8; LAYER_SUPERSLAB_DESCRIPTOR_SIZE];
        buf.copy_from_slice(&bytes[start..start + LAYER_SUPERSLAB_DESCRIPTOR_SIZE]);
        layers.push(LayerSuperSlabDescriptor::from_le_bytes(&buf));
    }

    validate_superslab_descriptors(bytes.len() as u64, &header, &layers)?;

    let p_workers = if layers.len() >= 2 && bytes.len() >= PARALLEL_SUPERSLAB_CRC_MIN_BYTES {
        default_physical_p_core_worker_count(8).clamp(1, layers.len())
    } else {
        1
    };

    if p_workers <= 1 {
        validate_superslab_image(bytes, &header, &layers)?;
    } else {
        let next_layer = AtomicUsize::new(0);
        let earliest_err_layer = AtomicUsize::new(usize::MAX);
        let results: Vec<Mutex<Option<SlabValidationError>>> =
            (0..layers.len()).map(|_| Mutex::new(None)).collect();

        let worker_fn = || {
            loop {
                let idx = next_layer.fetch_add(1, Ordering::Relaxed);
                if idx >= layers.len() || idx > earliest_err_layer.load(Ordering::Relaxed) {
                    break;
                }
                if let Err(err) =
                    validate_one_layer_superslab_crc(idx, bytes, &header, &layers[idx])
                {
                    if let Ok(mut slot) = results[idx].lock() {
                        *slot = Some(err);
                    }
                    let _ = earliest_err_layer.fetch_min(idx, Ordering::Relaxed);
                }
            }
        };

        std::thread::scope(|s| {
            for _ in 1..p_workers {
                s.spawn(worker_fn);
            }
            worker_fn();
        });

        for slot_mu in results {
            if let Ok(mut guard) = slot_mu.lock() {
                if let Some(err) = guard.take() {
                    return Err(SlabStoreError::Validation(err));
                }
            }
        }
    }

    Ok((header, layers))
}

#[derive(Debug)]
enum SlabBacking {
    FileMmap(ReadOnlyFileMmap),
    OwnedArena(AlignedArena),
}

impl SlabBacking {
    #[inline]
    const fn len(&self) -> usize {
        match self {
            Self::FileMmap(m) => m.len(),
            Self::OwnedArena(a) => a.len(),
        }
    }

    #[inline]
    const fn hugepage_advised(&self) -> bool {
        match self {
            Self::FileMmap(m) => m.hugepage_advised(),
            Self::OwnedArena(a) => a.hugepage_advised(),
        }
    }

    #[inline]
    const fn is_file_backed(&self) -> bool {
        matches!(self, Self::FileMmap(_))
    }

    #[inline]
    fn as_ptr_addr(&self) -> usize {
        match self {
            Self::FileMmap(m) => m.as_ptr_addr(),
            Self::OwnedArena(a) => a.as_ptr_addr(),
        }
    }

    #[inline]
    fn is_aligned_to(&self, align: usize) -> bool {
        match self {
            Self::FileMmap(m) => m.is_aligned_to(align),
            Self::OwnedArena(a) => a.is_aligned_to(align),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::FileMmap(m) => m.as_slice(),
            Self::OwnedArena(a) => a.as_slice(),
        }
    }

    #[inline]
    fn reclaim_cold_pages(&self) -> Result<(), ArenaError> {
        match self {
            Self::FileMmap(m) => m.reclaim_cold_pages(),
            Self::OwnedArena(_) => Ok(()),
        }
    }
}

/// Verified `DHSLAB02` SuperSlab generation backed by either a zero-copy read-only
/// [`ReadOnlyFileMmap`] or an owned `2 MiB`-aligned [`AlignedArena`].
#[derive(Debug)]
pub struct LoadedSuperSlabGeneration {
    header: SuperSlabHeader,
    layers: Vec<LayerSuperSlabDescriptor>,
    backing: SlabBacking,
}

impl LoadedSuperSlabGeneration {
    /// Map `path` directly via [`ReadOnlyFileMmap::open_arena`] (`0` anonymous full-file copy),
    /// run multi-core `deserialize_dhslab02` validation, and preserve up to
    /// `MemAvailable - 6 GiB` ([`recommended_linux_slab_warm_budget_bytes`]) of verified pages warm
    /// in the Linux DDR5 page cache while reclaiming only any cold tail exceeding available headroom.
    pub fn from_file(path: &std::path::Path) -> Result<Self, SlabStoreError> {
        let warm_budget = recommended_linux_slab_warm_budget_bytes().unwrap_or(0);
        Self::from_file_with_warm_budget(path, warm_budget)
    }

    /// Map `path` directly via [`ReadOnlyFileMmap::open_arena`] and validate `DHSLAB02`, keeping
    /// up to `warm_budget_bytes` (`2 MiB`-aligned down) resident in page cache while reclaiming
    /// only the cold tail `[warm_budget_bytes & !((2 << 20) - 1) .. file_len]`:
    /// - `warm_budget_bytes == 0`: reclaim all pages (`reclaim_cold_pages()`).
    /// - `warm_budget_bytes >= file_len`: skip reclaim completely (`100%` warm DDR5 page cache).
    /// - Otherwise: reclaim only `[tail_start .. file_len]` via `reclaim_cold_pages_range`.
    pub fn from_file_with_warm_budget(
        path: &std::path::Path,
        warm_budget_bytes: usize,
    ) -> Result<Self, SlabStoreError> {
        let mmap = ReadOnlyFileMmap::open_arena(path)?;
        let (header, layers) = deserialize_dhslab02(mmap.as_slice())?;
        let file_len = mmap.len();
        if warm_budget_bytes == 0 {
            mmap.reclaim_cold_pages()?;
        } else if warm_budget_bytes < file_len {
            let tail_start = warm_budget_bytes & !((2usize << 20) - 1);
            if tail_start == 0 {
                mmap.reclaim_cold_pages()?;
            } else if tail_start < file_len {
                mmap.reclaim_cold_pages_range(tail_start, file_len - tail_start)?;
            }
        }
        Ok(Self {
            header,
            layers,
            backing: SlabBacking::FileMmap(mmap),
        })
    }

    /// Validate and copy a `DHSLAB02` byte stream into a `2 MiB`-aligned HugePage arena.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SlabStoreError> {
        let (header, layers) = deserialize_dhslab02(bytes)?;
        let mut arena = AlignedArena::new_hugepage_aligned(bytes.len())?;
        arena.copy_from_slice_at(0, bytes)?;
        Ok(Self {
            header,
            layers,
            backing: SlabBacking::OwnedArena(arena),
        })
    }

    /// Take ownership of an already-allocated `2 MiB`-aligned `DHSLAB02` [`AlignedArena`].
    pub fn from_aligned_arena(arena: AlignedArena) -> Result<Self, SlabStoreError> {
        let (header, layers) = deserialize_dhslab02(arena.as_slice())?;
        Ok(Self {
            header,
            layers,
            backing: SlabBacking::OwnedArena(arena),
        })
    }

    #[must_use]
    pub const fn header(&self) -> &SuperSlabHeader {
        &self.header
    }

    #[must_use]
    pub const fn topology(&self) -> ModelTopologySpec {
        self.header.topology()
    }

    #[must_use]
    pub const fn layer_activation_bytes(&self) -> usize {
        self.header.layer_activation_bytes()
    }

    #[must_use]
    pub fn layers(&self) -> &[LayerSuperSlabDescriptor] {
        &self.layers
    }

    #[must_use]
    pub const fn is_file_backed(&self) -> bool {
        self.backing.is_file_backed()
    }

    /// Reclaim resident cold pages (`madvise(MADV_DONTNEED)` + `posix_fadvise` on `FileMmap`;
    /// safe `Ok(())` no-op on `OwnedArena`).
    pub fn reclaim_cold_pages(&self) -> Result<(), SlabStoreError> {
        self.backing.reclaim_cold_pages().map_err(SlabStoreError::from)
    }

    #[must_use]
    pub fn is_hugepage_aligned(&self) -> bool {
        self.backing.is_aligned_to(HUGEPAGE_ALIGN)
    }

    #[must_use]
    pub const fn hugepage_advised(&self) -> bool {
        self.backing.hugepage_advised()
    }

    #[must_use]
    pub fn arena_ptr_addr(&self) -> usize {
        self.backing.as_ptr_addr()
    }

    #[must_use]
    pub const fn arena_len(&self) -> usize {
        self.backing.len()
    }

    /// $O(1)$ zero-allocation lookup of `(ExpertSubSlice, &[u8])` in `layer_idx` for `expert_id`.
    ///
    /// Guaranteed `64 B`-aligned slice (`ptr % 64 == 0`) because `backing` is at least `64 B`-aligned
    /// (`2 MiB` on HugePage arenas/Linux `MAP_FIXED`, `64 KiB` on Windows `MapViewOfFile`),
    /// `layer_offset` is `2 MiB`-aligned, and `sub_offset_64b * 64` is `64 B`-aligned!
    #[must_use]
    pub fn layer_expert_slice(
        &self,
        layer_idx: usize,
        expert_id: u32,
    ) -> Option<(ExpertSubSlice, &[u8])> {
        let ld = self.layers.get(layer_idx)?;
        if expert_id >= self.header.experts_per_layer {
            return None;
        }
        let base = ld.layer_offset as usize;
        let entry_off = base + (expert_id as usize) * EXPERT_SUBSLICE_SIZE;
        let bytes = self.backing.as_slice();
        let mut sub_buf = [0u8; EXPERT_SUBSLICE_SIZE];
        sub_buf.copy_from_slice(&bytes[entry_off..entry_off + EXPERT_SUBSLICE_SIZE]);
        let sub = ExpertSubSlice::from_le_bytes(&sub_buf);
        if !sub.is_cold_populated() || sub.expert_id != expert_id {
            return None;
        }
        let p_start = base + (sub.rel_offset_bytes() as usize);
        let p_end = p_start + (sub.len_bytes() as usize);
        Some((sub, &bytes[p_start..p_end]))
    }

    /// Zero-allocation lookup of `layer_idx`'s `64 B`-aligned `PleLookupPort` slot (`640 KiB` default).
    #[must_use]
    pub fn layer_ple_slot(&self, layer_idx: usize) -> Option<&[u8]> {
        let ld = self.layers.get(layer_idx)?;
        let start = (ld.layer_offset as usize) + (ld.ple_offset_rel as usize);
        let end = start + (self.header.ple_slot_bytes as usize);
        Some(&self.backing.as_slice()[start..end])
    }

    /// Zero-allocation read of `layer_idx`'s `DeltaNetFooterSummary` (`30L` recurrent digest).
    #[must_use]
    pub fn layer_deltanet_footer(&self, layer_idx: usize) -> Option<DeltaNetFooterSummary> {
        let ld = self.layers.get(layer_idx)?;
        let start = (ld.layer_offset as usize) + (ld.footer_offset_rel as usize);
        let mut buf = [0u8; DELTANET_FOOTER_SIZE];
        buf.copy_from_slice(&self.backing.as_slice()[start..start + DELTANET_FOOTER_SIZE]);
        Some(DeltaNetFooterSummary::from_le_bytes(&buf))
    }

    /// Detect whether this `DHSLAB02` generation stores unified `4-bit` (`Q4FF`) cold experts
    /// (`QUANT_FORMAT_IQ4_XS_4_25B` -> `Some(Iq4Xs)`, `QUANT_FORMAT_Q4_K_4_50B` -> `Some(Q4K)`),
    /// returning `None` for legacy `VQ165` / `1.58-bit` slabs.
    #[must_use]
    pub fn detected_q4_quant_kind(&self) -> Option<WeightQuantKind> {
        let epl = self.header.experts_per_layer;
        for l in 0..self.layers.len() {
            for e in 0..epl {
                if let Some((sub, slice)) = self.layer_expert_slice(l, e) {
                    if sub.quant_format == QUANT_FORMAT_IQ4_XS_4_25B {
                        return Some(WeightQuantKind::Iq4Xs);
                    }
                    if sub.quant_format == QUANT_FORMAT_Q4_K_4_50B {
                        return Some(WeightQuantKind::Q4K);
                    }
                    if crate::simd_q4::is_cold_expert_q4_ffn_slice(slice) {
                        if let Ok(hdr) = crate::simd_q4::decode_cold_expert_q4_header(slice) {
                            return hdr.weight_quant_kind();
                        }
                    }
                    return None;
                }
            }
        }
        None
    }
}

struct GenerationSlot {
    active_readers: AtomicU32,
    data: RwLock<Option<LoadedSuperSlabGeneration>>,
}

impl GenerationSlot {
    fn new(gen: Option<LoadedSuperSlabGeneration>) -> Self {
        Self {
            active_readers: AtomicU32::new(0),
            data: RwLock::new(gen),
        }
    }
}

/// RAII reader guard decrementing per-generation `active_readers: AtomicU32` on drop.
///
/// Guarantees zero heap allocation on acquisition and drop.
pub struct SlabReadGuard<'a> {
    active_readers: &'a AtomicU32,
    guard: RwLockReadGuard<'a, Option<LoadedSuperSlabGeneration>>,
    epoch: u64,
}

impl<'a> SlabReadGuard<'a> {
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    #[must_use]
    pub fn generation(&self) -> Option<&LoadedSuperSlabGeneration> {
        self.guard.as_ref()
    }
}

impl Drop for SlabReadGuard<'_> {
    fn drop(&mut self) {
        self.active_readers.fetch_sub(1, Ordering::Release);
    }
}

/// Double-buffered reader-refcounted Epoch Hot-Swap `DHSLAB02` SuperSlab store.
pub struct EpochSlabStore {
    slots: [GenerationSlot; 2],
    active_idx: AtomicUsize,
    epoch: AtomicU64,
    drain_then_replace: bool,
    swap_lock: Mutex<()>,
}

impl EpochSlabStore {
    #[must_use]
    pub fn new(initial: LoadedSuperSlabGeneration, host_ram_gb: u32) -> Self {
        Self {
            slots: [GenerationSlot::new(Some(initial)), GenerationSlot::new(None)],
            active_idx: AtomicUsize::new(0),
            epoch: AtomicU64::new(1),
            drain_then_replace: host_ram_gb < 16,
            swap_lock: Mutex::new(()),
        }
    }

    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn active_readers_for_slot(&self, slot_idx: usize) -> u32 {
        self.slots[slot_idx & 1]
            .active_readers
            .load(Ordering::Acquire)
    }

    #[must_use]
    pub fn active_slot_index(&self) -> usize {
        self.active_idx.load(Ordering::Acquire) & 1
    }

    /// Acquire a zero-alloc RAII reader guard for the active `DHSLAB02` SuperSlab generation.
    ///
    /// Loop-verifies `active_idx == idx` after acquiring `slots[idx].data.read()` (`ENG-09`) so
    /// a concurrent `hot_swap` can never hand a reader a reclaimed `None` slot.
    pub fn acquire_reader(&self) -> Result<SlabReadGuard<'_>, SlabStoreError> {
        loop {
            let idx = self.active_idx.load(Ordering::Acquire) & 1;
            self.slots[idx].active_readers.fetch_add(1, Ordering::AcqRel);
            let guard = match self.slots[idx].data.read() {
                Ok(g) => g,
                Err(_) => {
                    self.slots[idx].active_readers.fetch_sub(1, Ordering::Release);
                    return Err(SlabStoreError::LockPoisoned);
                }
            };
            let cur_idx = self.active_idx.load(Ordering::Acquire) & 1;
            if cur_idx == idx {
                let epoch = self.epoch.load(Ordering::Acquire);
                return Ok(SlabReadGuard {
                    active_readers: &self.slots[idx].active_readers,
                    guard,
                    epoch,
                });
            }
            drop(guard);
            self.slots[idx].active_readers.fetch_sub(1, Ordering::Release);
        }
    }

    fn retire_generation_opt(old: Option<LoadedSuperSlabGeneration>) {
        if let Some(old_gen) = old {
            let _ = old_gen.reclaim_cold_pages();
        }
    }

    fn commit_loaded_generation(
        &self,
        loaded: LoadedSuperSlabGeneration,
    ) -> Result<u64, SlabStoreError> {
        let _swap_guard = self
            .swap_lock
            .lock()
            .map_err(|_| SlabStoreError::LockPoisoned)?;

        let cur_idx = self.active_idx.load(Ordering::Acquire) & 1;
        let next_idx = 1 - cur_idx;

        if self.drain_then_replace {
            let cur_busy = self.slots[cur_idx].active_readers.load(Ordering::Acquire);
            if cur_busy > 0 {
                return Err(SlabStoreError::HotSwapReadersBusy {
                    active_readers: cur_busy,
                });
            }
            let standby_busy = self.slots[next_idx].active_readers.load(Ordering::Acquire);
            if standby_busy > 0 {
                return Err(SlabStoreError::HotSwapReadersBusy {
                    active_readers: standby_busy,
                });
            }
            // Populate standby BEFORE switching `active_idx` and reclaiming old slot (`ENG-09`):
            // active generation is NEVER dropped before swap commit!
            {
                let mut new_w = self.slots[next_idx]
                    .data
                    .write()
                    .map_err(|_| SlabStoreError::LockPoisoned)?;
                *new_w = Some(loaded);
            }
            self.active_idx.store(next_idx, Ordering::Release);
            let new_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;

            let mut retired = None;
            if self.slots[cur_idx].active_readers.load(Ordering::Acquire) == 0 {
                if let Ok(mut old_w) = self.slots[cur_idx].data.try_write() {
                    if self.slots[cur_idx].active_readers.load(Ordering::Acquire) == 0 {
                        retired = old_w.take();
                    }
                }
            }
            Self::retire_generation_opt(retired);
            return Ok(new_epoch);
        }

        let standby_busy = self.slots[next_idx].active_readers.load(Ordering::Acquire);
        if standby_busy > 0 {
            return Err(SlabStoreError::HotSwapReadersBusy {
                active_readers: standby_busy,
            });
        }
        {
            let mut next_w = self.slots[next_idx]
                .data
                .write()
                .map_err(|_| SlabStoreError::LockPoisoned)?;
            *next_w = Some(loaded);
        }

        self.active_idx.store(next_idx, Ordering::Release);
        let new_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;

        let mut retired = None;
        if self.slots[cur_idx].active_readers.load(Ordering::Acquire) == 0 {
            if let Ok(mut old_w) = self.slots[cur_idx].data.try_write() {
                if self.slots[cur_idx].active_readers.load(Ordering::Acquire) == 0 {
                    retired = old_w.take();
                }
            }
        }
        Self::retire_generation_opt(retired);
        Ok(new_epoch)
    }

    /// Atomically hot-swap the active `DHSLAB02` generation after full bounds + CRC32C verification.
    pub fn hot_swap(&self, replacement_bytes: &[u8]) -> Result<u64, SlabStoreError> {
        let loaded = LoadedSuperSlabGeneration::from_bytes(replacement_bytes)?;
        self.commit_loaded_generation(loaded)
    }

    pub fn try_reclaim_standby(&self) -> bool {
        let Ok(_swap_guard) = self.swap_lock.try_lock() else {
            return false;
        };
        let standby_idx = 1 - (self.active_idx.load(Ordering::Acquire) & 1);
        if self.slots[standby_idx].active_readers.load(Ordering::Acquire) != 0 {
            return false;
        }
        let mut retired = None;
        let mut did_reclaim = false;
        if let Ok(mut guard) = self.slots[standby_idx].data.try_write() {
            if self.slots[standby_idx].active_readers.load(Ordering::Acquire) == 0 {
                retired = guard.take();
                did_reclaim = true;
            }
        }
        Self::retire_generation_opt(retired);
        did_reclaim
    }

    /// Atomically hot-swap to a file-backed `DHSLAB02` image (`0` anonymous full-file copy),
    /// preserving `MemAvailable - 6 GiB` warm DDR5 page cache on the incoming model while
    /// reclaiming cold pages on the retired generation.
    pub fn hot_swap_file(&self, replacement_path: &std::path::Path) -> Result<u64, SlabStoreError> {
        let loaded = LoadedSuperSlabGeneration::from_file(replacement_path)?;
        self.commit_loaded_generation(loaded)
    }

    /// Alias for [`Self::hot_swap_file`] preserving `MemAvailable`-aware warm page cache budget.
    pub fn hot_swap_from_file(
        &self,
        replacement_path: &std::path::Path,
    ) -> Result<u64, SlabStoreError> {
        self.hot_swap_file(replacement_path)
    }

    /// Atomically hot-swap to a file-backed `DHSLAB02` image with an explicit `warm_budget_bytes`
    /// page-cache retention ceiling.
    pub fn hot_swap_file_with_warm_budget(
        &self,
        replacement_path: &std::path::Path,
        warm_budget_bytes: usize,
    ) -> Result<u64, SlabStoreError> {
        let loaded =
            LoadedSuperSlabGeneration::from_file_with_warm_budget(replacement_path, warm_budget_bytes)?;
        self.commit_loaded_generation(loaded)
    }

    /// Reclaim cold file pages on the active generation if present.
    /// Returns `Ok(true)` if an active file-backed generation was reclaimed, `Ok(false)` otherwise.
    pub fn reclaim_active_cold_pages(&self) -> Result<bool, SlabStoreError> {
        let guard = self.acquire_reader()?;
        if let Some(gen) = guard.generation() {
            gen.reclaim_cold_pages()?;
            Ok(gen.is_file_backed())
        } else {
            Ok(false)
        }
    }

    /// Drop active and standby generations once `active_readers == 0` (used by `UnloadModel`).
    pub fn unload_all(&self) -> Result<(), SlabStoreError> {
        let _swap_guard = self
            .swap_lock
            .lock()
            .map_err(|_| SlabStoreError::LockPoisoned)?;
        for slot in &self.slots {
            let busy = slot.active_readers.load(Ordering::Acquire);
            if busy > 0 {
                return Err(SlabStoreError::HotSwapReadersBusy {
                    active_readers: busy,
                });
            }
        }
        let mut g0 = self.slots[0]
            .data
            .write()
            .map_err(|_| SlabStoreError::LockPoisoned)?;
        let mut g1 = self.slots[1]
            .data
            .write()
            .map_err(|_| SlabStoreError::LockPoisoned)?;
        for slot in &self.slots {
            let busy = slot.active_readers.load(Ordering::Acquire);
            if busy > 0 {
                return Err(SlabStoreError::HotSwapReadersBusy {
                    active_readers: busy,
                });
            }
        }
        let old0 = g0.take();
        let old1 = g1.take();
        self.epoch.fetch_add(1, Ordering::AcqRel);
        drop(g0);
        drop(g1);
        Self::retire_generation_opt(old0);
        Self::retire_generation_opt(old1);
        Ok(())
    }
}

/// L3 Cache Sentinel Budgeter (`openspec/specs/slab-and-lut-engine/spec.md` §2 &
/// `08_EXTREME_PERFORMANCE_OPTIMIZATION.md` §4.3):
/// - On `<= 24 MiB` L3 caches (`16 MiB` `i7-11700K` / `Ryzen 6900HX`), enforces `DEFAULT_ETA = 0.35`
///   (`<= 5.6 MiB`) so the always-on L3 sentinel never self-evicts while dGPU rests in `P8`.
/// - On `>= 24 MiB` shared L3 caches (`30 MiB` `i7-13700K`), scales to `LARGE_L3_ETA = 0.60`
///   (`18.0 MiB` = ~7 ways of 12-way `30 MiB` L3, leaving `12.0 MiB` headroom for IPC/scratch/E-cores).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3SentinelBudget {
    pub l3_bytes: u64,
    pub ceiling_bytes: u64,
    pub sentinel_1_58b_bytes: u64,
    pub endocrine_hot_index_bytes: u64,
}

impl L3SentinelBudget {
    pub const DEFAULT_ETA: f64 = 0.35;
    pub const LARGE_L3_THRESHOLD_BYTES: u64 = 24 * 1024 * 1024;
    pub const LARGE_L3_ETA: f64 = 0.60;

    /// Select the hardware-appropriate L3 occupancy fraction (`0.60` for `>= 24 MiB` L3 such as
    /// `30 MiB` `i7-13700K`, `0.35` for smaller L3 caches).
    #[inline]
    #[must_use]
    pub const fn effective_eta_for_l3(l3_bytes: u64) -> f64 {
        if l3_bytes >= Self::LARGE_L3_THRESHOLD_BYTES {
            Self::LARGE_L3_ETA
        } else {
            Self::DEFAULT_ETA
        }
    }

    /// Clamp requested sentinel and hot-index budgets under an explicit L3 fraction `eta`.
    #[must_use]
    pub fn clamp_for_l3_with_eta(
        l3_bytes: u64,
        req_sentinel_1_58b: u64,
        req_endocrine_hot_index: u64,
        eta: f64,
    ) -> Self {
        let safe_eta = if eta.is_finite() {
            eta.clamp(0.05, 1.0)
        } else {
            Self::DEFAULT_ETA
        };
        let [s, h] = l3_budget_clamp(
            l3_bytes,
            req_sentinel_1_58b,
            req_endocrine_hot_index,
            safe_eta,
        );
        let ceiling_bytes = ((safe_eta * (l3_bytes as f64)).floor().max(0.0)) as u64;
        Self {
            l3_bytes,
            ceiling_bytes,
            sentinel_1_58b_bytes: s,
            endocrine_hot_index_bytes: h,
        }
    }

    #[must_use]
    pub fn clamp_for_l3(
        l3_bytes: u64,
        req_sentinel_1_58b: u64,
        req_endocrine_hot_index: u64,
    ) -> Self {
        Self::clamp_for_l3_with_eta(
            l3_bytes,
            req_sentinel_1_58b,
            req_endocrine_hot_index,
            Self::effective_eta_for_l3(l3_bytes),
        )
    }

    #[must_use]
    pub const fn total_clamped_bytes(&self) -> u64 {
        self.sentinel_1_58b_bytes + self.endocrine_hot_index_bytes
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct KvSlotMeta {
    prefix_hash: u64,
    token_len: u32,
    byte_len: u32,
    last_tick: u64,
    crc32c: u32,
    occupied: bool,
    pinned: bool,
}

/// Fixed-capacity KV-prefix ring backed by a single pre-allocated `AlignedArena` (`0 B` post-init alloc).
#[derive(Debug)]
pub struct KvPrefixRing {
    arena: AlignedArena,
    slot_capacity_bytes: usize,
    meta: Vec<KvSlotMeta>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl KvPrefixRing {
    pub fn new(kv_prefix_slots: usize, slot_capacity_bytes: usize) -> Result<Self, SlabStoreError> {
        if kv_prefix_slots == 0 || slot_capacity_bytes == 0 {
            return Err(SlabStoreError::KvRingCapacityZero);
        }
        let aligned_slot = (slot_capacity_bytes + (CACHELINE_ALIGN - 1)) & !(CACHELINE_ALIGN - 1);
        let total_bytes = kv_prefix_slots
            .checked_mul(aligned_slot)
            .ok_or(ArenaError::InvalidLayout {
                len: usize::MAX,
                align: CACHELINE_ALIGN,
            })?;
        let arena = AlignedArena::new_cacheline_aligned(total_bytes)?;
        let meta = vec![KvSlotMeta::default(); kv_prefix_slots];
        Ok(Self {
            arena,
            slot_capacity_bytes: aligned_slot,
            meta,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    #[must_use]
    pub fn slots(&self) -> usize {
        self.meta.len()
    }

    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    #[must_use]
    pub fn lookup(&mut self, prefix_hash: u64) -> Option<(u32, &[u8])> {
        self.tick = self.tick.wrapping_add(1);
        let mut found_idx = None;
        for (i, slot) in self.meta.iter().enumerate() {
            if slot.occupied && slot.prefix_hash == prefix_hash {
                found_idx = Some(i);
                break;
            }
        }
        if let Some(i) = found_idx {
            self.meta[i].last_tick = self.tick;
            self.hits += 1;
            let base = i * self.slot_capacity_bytes;
            let len = self.meta[i].byte_len as usize;
            let token_len = self.meta[i].token_len;
            return Some((token_len, &self.arena.as_slice()[base..base + len]));
        }
        self.misses += 1;
        None
    }

    #[must_use]
    pub fn lookup_verified(&mut self, prefix_hash: u64) -> Option<(u32, &[u8])> {
        self.tick = self.tick.wrapping_add(1);
        let mut found_idx = None;
        for (i, slot) in self.meta.iter().enumerate() {
            if slot.occupied && slot.prefix_hash == prefix_hash {
                found_idx = Some(i);
                break;
            }
        }
        if let Some(i) = found_idx {
            let base = i * self.slot_capacity_bytes;
            let len = self.meta[i].byte_len as usize;
            let expected = self.meta[i].crc32c;
            if crc32c(&self.arena.as_slice()[base..base + len]) == expected {
                self.meta[i].last_tick = self.tick;
                self.hits += 1;
                return Some((self.meta[i].token_len, &self.arena.as_slice()[base..base + len]));
            }
        }
        self.misses += 1;
        None
    }

    pub fn insert(
        &mut self,
        prefix_hash: u64,
        token_len: u32,
        kv_bytes: &[u8],
        pinned: bool,
    ) -> Result<usize, SlabStoreError> {
        if kv_bytes.len() > self.slot_capacity_bytes {
            return Err(SlabStoreError::KvPayloadTooLarge {
                len: kv_bytes.len(),
                slot_capacity: self.slot_capacity_bytes,
            });
        }
        self.tick = self.tick.wrapping_add(1);

        let mut target_idx = None;
        for (i, slot) in self.meta.iter().enumerate() {
            if slot.occupied && slot.prefix_hash == prefix_hash {
                target_idx = Some(i);
                break;
            }
        }
        if target_idx.is_none() {
            for (i, slot) in self.meta.iter().enumerate() {
                if !slot.occupied {
                    target_idx = Some(i);
                    break;
                }
            }
        }
        if target_idx.is_none() {
            let mut best_unpinned: Option<(usize, u64)> = None;
            let mut best_any: (usize, u64) = (0, u64::MAX);
            for (i, slot) in self.meta.iter().enumerate() {
                if slot.last_tick < best_any.1 {
                    best_any = (i, slot.last_tick);
                }
                if !slot.pinned {
                    if let Some((_, t)) = best_unpinned {
                        if slot.last_tick < t {
                            best_unpinned = Some((i, slot.last_tick));
                        }
                    } else {
                        best_unpinned = Some((i, slot.last_tick));
                    }
                }
            }
            target_idx = Some(best_unpinned.map_or(best_any.0, |(i, _)| i));
            self.evictions += 1;
        }

        let idx = target_idx.unwrap_or(0);
        let base = idx * self.slot_capacity_bytes;
        self.arena.copy_from_slice_at(base, kv_bytes)?;
        let crc = crc32c(kv_bytes);
        self.meta[idx] = KvSlotMeta {
            prefix_hash,
            token_len,
            byte_len: kv_bytes.len() as u32,
            last_tick: self.tick,
            crc32c: crc,
            occupied: true,
            pinned,
        };
        Ok(idx)
    }
}

/// Output of one [`ElasticPoolController::evaluate`] tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolDecision {
    pub mode: HugePagePoolMode,
    pub target_pool_mb: u32,
    pub reclaim_active: bool,
    pub in_cooldown: bool,
    pub cooldown_remaining_ms: u64,
}

/// Stateful `ElasticHugePagePolicy` controller enforcing `2,000 ms` hysteresis cooldown.
#[derive(Debug, Clone)]
pub struct ElasticPoolController {
    policy: ElasticHugePagePolicy,
    reclaimed: bool,
    last_reclaim_mono_ms: Option<u64>,
    active_pool_mb: u32,
    reclaim_events: u64,
    expand_events: u64,
}

impl ElasticPoolController {
    #[must_use]
    pub const fn new(policy: ElasticHugePagePolicy) -> Self {
        Self {
            active_pool_mb: policy.target_pool_mb,
            policy,
            reclaimed: false,
            last_reclaim_mono_ms: None,
            reclaim_events: 0,
            expand_events: 0,
        }
    }

    #[must_use]
    pub const fn policy(&self) -> &ElasticHugePagePolicy {
        &self.policy
    }

    #[must_use]
    pub const fn active_pool_mb(&self) -> u32 {
        self.active_pool_mb
    }

    #[must_use]
    pub const fn reclaim_events(&self) -> u64 {
        self.reclaim_events
    }

    #[must_use]
    pub const fn expand_events(&self) -> u64 {
        self.expand_events
    }

    pub fn evaluate(&mut self, sample: &PsiSample) -> PoolDecision {
        let low_mem_floor = self.policy.mode == HugePagePoolMode::Elastic
            && sample.mem_available_mb > 0
            && sample.mem_available_mb < 1536;
        let pressure_high = self.policy.should_reclaim(sample.mem_some_pct) || low_mem_floor;

        if pressure_high {
            if !self.reclaimed {
                self.reclaim_events += 1;
            }
            self.reclaimed = true;
            self.last_reclaim_mono_ms = Some(sample.sample_mono_ms);
            self.active_pool_mb = self.policy.reclaim_pool_mb;
            return PoolDecision {
                mode: self.policy.mode,
                target_pool_mb: self.active_pool_mb,
                reclaim_active: true,
                in_cooldown: false,
                cooldown_remaining_ms: self.policy.hysteresis_cooldown_ms,
            };
        }

        if self.reclaimed {
            let elapsed = self
                .last_reclaim_mono_ms
                .map_or(self.policy.hysteresis_cooldown_ms, |t| {
                    sample.sample_mono_ms.saturating_sub(t)
                });
            if elapsed < self.policy.hysteresis_cooldown_ms {
                return PoolDecision {
                    mode: self.policy.mode,
                    target_pool_mb: self.active_pool_mb,
                    reclaim_active: true,
                    in_cooldown: true,
                    cooldown_remaining_ms: self.policy.hysteresis_cooldown_ms - elapsed,
                };
            }
            self.reclaimed = false;
            self.expand_events += 1;
            self.active_pool_mb = self.policy.target_pool_mb;
        }

        PoolDecision {
            mode: self.policy.mode,
            target_pool_mb: self.active_pool_mb,
            reclaim_active: false,
            in_cooldown: false,
            cooldown_remaining_ms: 0,
        }
    }
}

/// Default `640 KiB` `PleLookupPort` slot helper re-exported for callers building `40L` SuperSlabs.
pub const DEFAULT_SUPERSLAB_PLE_BYTES: u32 = DEFAULT_PLE_SLOT_BYTES;

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_contract::SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT;

    #[test]
    fn test_dhslab02_multisuper_serialize_o1_lookup_and_crc_audit() {
        let p0 = vec![0x55u8; 4096];
        let p1 = vec![0xAAu8; 4120]; // Non-64B input -> padded automatically to 4160 B (65 * 64B)!
        let ple_seed = [0xCCu8; 128];

        let l0_experts = [ColdExpertBuildEntry::vq165(7, 64, 256, &p0)];
        let mut micro = ColdExpertBuildEntry::vq165(19, 64, 256, &p1);
        micro.flags = SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT; // Legal on final layer 1!
        let l1_experts = [micro];

        let layers = [
            LayerSuperSlabBuildEntry {
                is_deltanet_layer: true,
                state_sequence_pos: 2048,
                recurrent_state_sha256: [0x33u8; 32],
                l2_norm_q16: 1024,
                boundary_deviation_q16: 512,
                cold_experts: &l0_experts,
                ple_data: &ple_seed,
            },
            LayerSuperSlabBuildEntry {
                is_deltanet_layer: false,
                state_sequence_pos: 2048,
                recurrent_state_sha256: [0x77u8; 32],
                l2_norm_q16: 0,
                boundary_deviation_q16: 900,
                cold_experts: &l1_experts,
                ple_data: &[],
            },
        ];

        let mut arena =
            serialize_dhslab02(&layers, 32, 256, 0.97, 0x01).expect("serialize DHSLAB02");
        assert!(arena.is_aligned_to(HUGEPAGE_ALIGN));

        let gen = LoadedSuperSlabGeneration::from_bytes(arena.as_slice()).expect("load DHSLAB02");
        assert!(gen.is_hugepage_aligned());
        assert_eq!(gen.header().layer_count, 2);
        assert_eq!(gen.header().deltanet_layer_count, 1);

        // O(1) lookup & 64B AVX-512 pointer alignment verification
        assert!(gen.layer_expert_slice(0, 0).is_none()); // Hot VRAM placeholder -> None
        let (sub7, s7) = gen.layer_expert_slice(0, 7).expect("layer 0 expert 7");
        assert_eq!(sub7.len_bytes(), 4096);
        assert_eq!((s7.as_ptr() as usize) % 64, 0);
        assert_eq!(s7, p0.as_slice());

        let (sub19, s19) = gen.layer_expert_slice(1, 19).expect("layer 1 expert 19");
        assert_eq!(sub19.len_bytes(), 4160);
        assert_eq!((s19.as_ptr() as usize) % 64, 0);
        assert_eq!(&s19[..p1.len()], p1.as_slice());

        // PLE slot & DeltaNet footer checks
        let ple0 = gen.layer_ple_slot(0).expect("layer 0 PLE");
        assert_eq!(&ple0[..128], &ple_seed);
        let f0 = gen.layer_deltanet_footer(0).expect("layer 0 footer");
        assert_eq!(f0.is_deltanet_layer, 1);
        assert_eq!(f0.recurrent_state_sha256, [0x33u8; 32]);

        // Bit flip inside layer 0 expert 7 -> MUST fail SubSliceCrcMismatch
        let flip_pos = (gen.layers()[0].layer_offset as usize)
            + (sub7.rel_offset_bytes() as usize)
            + 9;
        arena.as_mut_slice()[flip_pos] ^= 0x01;
        assert!(matches!(
            deserialize_dhslab02(arena.as_slice()),
            Err(SlabStoreError::Validation(
                SlabValidationError::SubSliceCrcMismatch { layer: 0, expert_id: 7, .. }
            ))
        ));
    }

    #[test]
    fn test_epoch_hot_swap_and_l3_sentinel_budgeter() {
        let p1 = [0x11u8; 256];
        let p2 = [0x22u8; 256];
        let img1 = serialize_single_layer_dhslab02(
            &[ColdExpertBuildEntry::vq165(0, 16, 64, &p1)],
            8,
            64,
            0.97,
        )
        .unwrap();
        let img2 = serialize_single_layer_dhslab02(
            &[ColdExpertBuildEntry::vq165(0, 16, 64, &p2)],
            8,
            64,
            0.97,
        )
        .unwrap();

        let store = EpochSlabStore::new(
            LoadedSuperSlabGeneration::from_aligned_arena(img1).unwrap(),
            32,
        );
        let r1 = store.acquire_reader().unwrap();
        assert_eq!(r1.epoch(), 1);
        let new_epoch = store.hot_swap(img2.as_slice()).unwrap();
        assert_eq!(new_epoch, 2);

        // Old reader still safely observes generation 1 while active_readers == 1
        let (_, s_old) = r1.generation().unwrap().layer_expert_slice(0, 0).unwrap();
        assert_eq!(s_old, &p1);
        drop(r1);
        assert!(store.try_reclaim_standby());

        let r2 = store.acquire_reader().unwrap();
        let (_, s_new) = r2.generation().unwrap().layer_expert_slice(0, 0).unwrap();
        assert_eq!(s_new, &p2);

        // L3 sentinel clamp on 16 MiB L3 (i7-11700K / 6900HX): <= 5,872,025 B (~5.60 MiB)
        let l3 = L3SentinelBudget::clamp_for_l3(16 * 1024 * 1024, 8_000_000, 4_000_000);
        assert!(l3.total_clamped_bytes() <= l3.ceiling_bytes);
        assert_eq!(l3.ceiling_bytes, 5_872_025);

        // L3 sentinel clamp on 30 MiB shared L3 (i7-13700K): 60% ceiling = 18 MiB (18,874,368 B)
        let l3_30m = L3SentinelBudget::clamp_for_l3(30 * 1024 * 1024, 16_000_000, 8_000_000);
        assert!(l3_30m.total_clamped_bytes() <= l3_30m.ceiling_bytes);
        assert_eq!(l3_30m.ceiling_bytes, 18 * 1024 * 1024);
    }

    #[test]
    fn test_file_backed_dhslab02_from_file_hot_swap_reclaim_and_unload() {
        let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let p_a = tmp_dir.join(format!("dhslab02_a_{}.bin", std::process::id()));
        let p_b = tmp_dir.join(format!("dhslab02_b_{}.bin", std::process::id()));

        let pay_a = [0x33u8; 256];
        let pay_b = [0x77u8; 256];
        let img_a = serialize_single_layer_dhslab02(
            &[ColdExpertBuildEntry::vq165(2, 16, 64, &pay_a)],
            8,
            64,
            0.97,
        )
        .unwrap();
        let img_b = serialize_single_layer_dhslab02(
            &[ColdExpertBuildEntry::vq165(2, 16, 64, &pay_b)],
            8,
            64,
            0.97,
        )
        .unwrap();
        std::fs::write(&p_a, img_a.as_slice()).unwrap();
        std::fs::write(&p_b, img_b.as_slice()).unwrap();

        let gen_a = LoadedSuperSlabGeneration::from_file(&p_a).expect("from_file A");
        assert!(gen_a.is_file_backed());
        assert_eq!(gen_a.arena_len(), img_a.len());
        let (_, slice_a) = gen_a.layer_expert_slice(0, 2).expect("expert 2 A");
        assert_eq!(slice_a, &pay_a);
        assert_eq!((slice_a.as_ptr() as usize) % CACHELINE_ALIGN, 0);
        gen_a.reclaim_cold_pages().expect("reclaim A");

        let store = EpochSlabStore::new(gen_a, 32);
        assert_eq!(store.reclaim_active_cold_pages().unwrap(), true);

        let ep2 = store.hot_swap_file(&p_b).expect("hot_swap_file B");
        assert_eq!(ep2, 2);
        {
            let guard = store.acquire_reader().unwrap();
            let g = guard.generation().unwrap();
            assert!(g.is_file_backed());
            let (_, slice_b) = g.layer_expert_slice(0, 2).expect("expert 2 B");
            assert_eq!(slice_b, &pay_b);
            // Active reader must block unload_all
            assert!(matches!(
                store.unload_all(),
                Err(SlabStoreError::HotSwapReadersBusy { active_readers: 1 })
            ));
        }
        store.unload_all().expect("unload_all ok once readers=0");
        assert_eq!(store.reclaim_active_cold_pages().unwrap(), false);
        assert!(store.acquire_reader().unwrap().generation().is_none());

        drop(store);
        let _ = std::fs::remove_file(&p_a);
        let _ = std::fs::remove_file(&p_b);
    }

    #[test]
    fn test_eng09_concurrent_hot_swap_and_warm_budget_parallel_crc() {
        use core::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let pay0 = [0x41u8; 256];
        let pay1 = [0x42u8; 256];
        let l0 = [ColdExpertBuildEntry::vq165(0, 16, 64, &pay0)];
        let l1 = [ColdExpertBuildEntry::vq165(1, 16, 64, &pay1)];
        let l2 = [ColdExpertBuildEntry::vq165(2, 16, 64, &pay0)];
        let l3 = [ColdExpertBuildEntry::vq165(3, 16, 64, &pay1)];
        let layers_4l = [
            LayerSuperSlabBuildEntry::new(true, &l0),
            LayerSuperSlabBuildEntry::new(true, &l1),
            LayerSuperSlabBuildEntry::new(true, &l2),
            LayerSuperSlabBuildEntry::new(false, &l3),
        ];
        let mut multi_arena =
            serialize_dhslab02(&layers_4l, 8, 64, 0.97, 0).expect("serialize 4L >= 8 MiB");
        assert!(
            multi_arena.len() >= PARALLEL_SUPERSLAB_CRC_MIN_BYTES,
            "4L slab must exercise multi-core parallel SuperSlab CRC32C path"
        );
        let (hdr4, descs4) =
            deserialize_dhslab02(multi_arena.as_slice()).expect("parallel 4L CRC ok");
        assert_eq!(hdr4.layer_count, 4);
        assert_eq!(descs4.len(), 4);

        // Corrupt BOTH layer 1 and layer 3 simultaneously -> parallel validator MUST
        // deterministically return the lowest-layer error (`layer: 1`)!
        let gen4 = LoadedSuperSlabGeneration::from_bytes(multi_arena.as_slice()).unwrap();
        let (sub_l1, _) = gen4.layer_expert_slice(1, 1).unwrap();
        let (sub_l3, _) = gen4.layer_expert_slice(3, 3).unwrap();
        let flip1 = (descs4[1].layer_offset as usize) + (sub_l1.rel_offset_bytes() as usize) + 3;
        let flip3 = (descs4[3].layer_offset as usize) + (sub_l3.rel_offset_bytes() as usize) + 5;
        multi_arena.as_mut_slice()[flip1] ^= 0x80;
        multi_arena.as_mut_slice()[flip3] ^= 0x40;
        assert!(matches!(
            deserialize_dhslab02(multi_arena.as_slice()),
            Err(SlabStoreError::Validation(
                SlabValidationError::SubSliceCrcMismatch {
                    layer: 1,
                    expert_id: 1,
                    ..
                }
            ))
        ));

        // Warm budget file loading: 0, partial (2 MiB + 512 KiB), and full
        let tmp_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let p_warm = tmp_dir.join(format!("dhslab02_warm_{}.bin", std::process::id()));
        let valid_2l = serialize_dhslab02(&layers_4l[..2], 8, 64, 0.97, 0).unwrap();
        std::fs::write(&p_warm, valid_2l.as_slice()).unwrap();

        for budget in [0usize, (2 << 20) + 512 * 1024, valid_2l.len() + 4096] {
            let g = LoadedSuperSlabGeneration::from_file_with_warm_budget(&p_warm, budget)
                .expect("from_file_with_warm_budget");
            assert!(g.is_file_backed());
            assert_eq!(g.layer_expert_slice(0, 0).unwrap().1, &pay0);
            assert_eq!(g.layer_expert_slice(1, 1).unwrap().1, &pay1);
        }
        let _ = std::fs::remove_file(&p_warm);

        // ENG-09 low-RAM drain_then_replace + concurrent readers/writers never observe `None`
        let img1 = serialize_single_layer_dhslab02(&l0, 8, 64, 0.97).unwrap();
        let img2 = serialize_single_layer_dhslab02(
            &[ColdExpertBuildEntry::vq165(0, 16, 64, &pay1)],
            8,
            64,
            0.97,
        )
        .unwrap();
        let bytes1 = Arc::new(img1.as_slice().to_vec());
        let bytes2 = Arc::new(img2.as_slice().to_vec());

        let low_ram = EpochSlabStore::new(
            LoadedSuperSlabGeneration::from_bytes(&bytes1).unwrap(),
            8,
        );
        assert!(low_ram.hot_swap(b"corrupt").is_err());
        assert_eq!(
            low_ram
                .acquire_reader()
                .unwrap()
                .generation()
                .unwrap()
                .layer_expert_slice(0, 0)
                .unwrap()
                .1,
            &pay0
        );

        let store = Arc::new(EpochSlabStore::new(
            LoadedSuperSlabGeneration::from_bytes(&bytes1).unwrap(),
            32,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let st = Arc::clone(&store);
            let sp = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut n = 0usize;
                while !sp.load(Ordering::Acquire) || n < 150 {
                    let g = st.acquire_reader().unwrap();
                    let gen = g.generation().expect("ENG-09 must never yield None");
                    let sl = gen.layer_expert_slice(0, 0).unwrap().1;
                    assert!(sl == &pay0 || sl == &pay1);
                    n += 1;
                }
            }));
        }
        let mut writers = Vec::new();
        for w in 0..2 {
            let st = Arc::clone(&store);
            let b1 = Arc::clone(&bytes1);
            let b2 = Arc::clone(&bytes2);
            writers.push(std::thread::spawn(move || {
                let mut ok = 0usize;
                for i in 0..60 {
                    let target = if (i + w) % 2 == 0 { &b2 } else { &b1 };
                    match st.hot_swap(target) {
                        Ok(_) => ok += 1,
                        Err(SlabStoreError::HotSwapReadersBusy { .. }) => std::thread::yield_now(),
                        Err(e) => panic!("unexpected hot_swap error: {e}"),
                    }
                }
                ok
            }));
        }
        let mut swaps = 0usize;
        for wh in writers {
            swaps += wh.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for rh in readers {
            rh.join().unwrap();
        }
        assert!(swaps > 0);
    }
}
