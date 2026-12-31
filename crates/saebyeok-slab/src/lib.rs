#![deny(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `2 MiB` `MADV_HUGEPAGE` SuperSlab arena, canonical `DHSLAB02` loader ($O(1)$ `ExpertSubSlice`,
//! `PleLookupPort`, `DeltaNetFooterSummary`), reader-refcounted `EpochSlabStore` hot-swap,
//! `L3SentinelBudget`, zero-alloc `KvPrefixRing`, unified `4-bit` (`IQ4_XS` / `Q4_K`) `AVX-VNNI`
//! & `VQ-1.65b` / `1.58-bit` ternary SIMD dispatchers, `GGUF` v2/v3 zero-copy + bounded streaming
//! importer, `DHSENS02` 16-slot lock-free sensory ring, and 3-tier Linux `FS_NOCOW_FL` NVMe manager.
//!
//! `#[allow(unsafe_code)]` is strictly quarantined to `aligned_arena.rs`, `simd_avx2.rs`, and `simd_avx512.rs`.

pub use saebyeok_contract;
pub use saebyeok_core;
pub use saebyeok_core::WORKSPACE_VERSION;

pub mod aligned_arena;
pub mod artifact_paths;
pub mod checkpoint_stream;
pub mod cold_pool;
pub mod dense_ffn;
pub mod fp8_stream;
pub mod gguf_import;
pub mod nocow_arena;
pub mod ple_store;
pub mod sensory_multi_ring;
pub mod simd_avx2;
pub mod simd_avx512;
pub mod simd_q4;
pub mod slab_store;
pub mod sleep_bank;
pub mod universal_import;
pub mod vision_stream;
pub mod vq_ffn_eval;

pub use aligned_arena::{
    apply_worker_thread_affinity_and_nice, default_physical_p_core_worker_count,
    discover_linux_physical_p_cores, pin_caller_thread_to_primary_p_core,
    probe_and_prepare_nocow_arena_os, read_linux_anon_hugepages_kb,
    read_linux_mem_available_bytes, read_linux_vma_anon_hugepages_kb,
    recommended_linux_slab_warm_budget_bytes, AlignedArena, ArenaError, CallerThreadAffinityGuard,
    DirectArenaReader, DirectArenaWriter, DirectBatchReadTelemetry, DirectBatchWriteTelemetry,
    DirectIoBackendKind, DirectIoError, DirectReadReq, DirectWriteReq, NocowArenaOsProbeReport,
    ReadOnlyFileMmap, SharedMemoryArena, SharedMemoryError, WorkerThreadControlReport,
    CACHELINE_ALIGN, DEFAULT_SLAB_PAGE_CACHE_HEADROOM_BYTES, HUGEPAGE_ALIGN,
    MAX_DIRECT_IO_QUEUE_DEPTH, MAX_DIRECT_READ_BYTES,
};
pub use artifact_paths::{
    has_any_canonical_saebyeok_artifact, resolve_model_file,
    validate_model_bundle_generation_consistency, ArtifactBundleGeneration, DEFAULT_HOT_FILENAME,
    DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
    DEFAULT_SLAB_FILENAME, DEFAULT_VIS_FILENAME, LEGACY_HOT_FILENAME, LEGACY_MTP_HOT_FILENAME,
    LEGACY_MTP_SLAB_FILENAME, LEGACY_PLE_FILENAME, LEGACY_SLAB_FILENAME, LEGACY_VIS_FILENAME,
    MODEL_ARCH_SIDECAR_FILENAME,
};
pub use checkpoint_stream::{
    convert_safetensors_to_saebyeok, convert_safetensors_to_saebyeok_with_options,
    emit_deterministic_4l_fixture, pack_cold_expert_vq_ffn, CheckpointModelConfig,
    ConversionReport, ConvertQuantOptions, SafetensorsDirectoryStreamer, TrunkQuantPolicy,
    MIXED_Q4K_MIN_ELEMS, STREAM_READ_CHUNK_BYTES,
};
pub use cold_pool::{
    ColdExpertWorkerPool, ColdI8ExpertMmapStore, ColdTurnSpinGuard, MAX_COLD_POOL_BATCH,
    MAX_SPEC_BATCH_TOKENS,
};
pub use dense_ffn::{
    eval_dense_ffn_i8_into, eval_dense_ffn_multi_token_i8_into, eval_dense_geglu_i8_into,
    eval_dense_swiglu_i8_into, DenseFfnError, DenseFfnScratch, DenseI8MatrixView,
};
pub use fp8_stream::{
    apply_fp8_scales_to_subrange, parse_optional_fp8_weight_block_size, resolve_fp8_block_size,
    resolve_ple_shared_scale_name, validate_fp8_scale_meta, Fp8ScaleCache,
    MAX_FP8_SCALE_CACHE_BYTES,
};
pub use gguf_import::{
    build_synthetic_gguf_bytes, import_gguf_model, parse_gguf_file, parse_gguf_header,
    parse_gguf_header_with_file_size, synthesize_tokenizer_codec_from_gguf,
    synthesize_tokenizer_json_from_gguf, GgufImportError, GgufImportMode, GgufImportOptions,
    GgufImportReport, GgufMetadataValue, GgufMmapModel, GgufParsedHeader, SyntheticGgufSpec,
    GGUF_MAX_ARRAY_ELEMENTS, MAX_GGUF_STREAM_RAM_BYTES,
};
pub use nocow_arena::{
    probe_report_permits_persistent_nocow, resolve_xdg_hippocampus_dir, DailyTbwBudgetGuard,
    DiscoveredRawPartition, HippocampusDiscoveryConfig, HippocampusDiscoveryReport,
    HippocampusProbeBackend, HippocampusWriteOutcome, NocowArenaError, OsHippocampusProbeBackend,
    SharedDailyTbwBudgetGuard, TieredHippocampusArena, DEFAULT_HIPPOCAMPUS_PARTLABEL,
    DEFAULT_NOCOW_ARENA_CAPACITY_BYTES, DEFAULT_NOCOW_ARENA_FILENAME, DEFAULT_VOLATILE_RAM_SLOTS,
    MAX_DAILY_NVME_WRITE_BYTES,
};
pub use ple_store::{
    current_scoped_ple_budget_cap_mib, with_scoped_ple_budget_cap_mib, write_dhple001_file,
    PleDirectStore, PleLookupStats, PleStoreError, ScopedPleBudgetCapGuard, PLE_MAX_BATCH_SECTORS,
};
pub use sensory_multi_ring::{
    parse_sensory_uri, validate_sensory_slot_name, MultiSlotSensoryRing, SensoryFrameSnapshot,
    SensoryRingError, DEFAULT_SENSORY_SLOT_NAMES, SENSORY_MAX_SLOT_PAYLOAD_BYTES,
    SENSORY_MULTI_MAX_SLOTS, SENSORY_MULTI_RING_MAGIC, SENSORY_MULTI_RING_VERSION,
    SENSORY_SLOT_NAME_MAX_BYTES,
};
pub use simd_avx2::{
    build_i16_split_luts, dequantize_i8_row_128_fast, dequantize_nf4_g32_row_128_fast,
    gemv_tiled_scalar_i32, host_supports_avx2, host_supports_avx2_vnni,
    int4_dequant_fma_gemv_checked, int4_dequant_fma_gemv_scalar, lut_scratch_len,
    pack_gemv_tiled_into, packed_gemv_tiled_len, sum_i8_x128_fast,
    try_iq4_xs_block_weighted_dot_avx2, try_iq4_xs_block_weighted_dot_avx2_vnni,
    try_iq4_xs_row_dot_q24_40_avx2, try_iq4_xs_row_dot_q24_40_avx2_vnni,
    try_q4_k_block_weighted_dots_avx2, try_q4_k_block_weighted_dots_avx2_vnni,
    try_q4_k_row_dot_q24_40_avx2, try_q4_k_row_dot_q24_40_avx2_vnni, SimdLutBackend,
    TernaryLutDispatcher, Vq165LutDispatcher, AVX2_SLICE_ALIGN_BYTES,
};
pub use simd_avx512::{
    host_supports_avx512_vbmi_vnni, try_iq4_xs_block_weighted_dot_avx512,
    try_iq4_xs_row_dot_q24_40_avx512, try_q4_k_block_weighted_dots_avx512,
    try_q4_k_row_dot_q24_40_avx512, AVX512_SLICE_ALIGN_BYTES,
};
pub use simd_q4::{
    decode_cold_expert_q4_header, decode_f16_mant_exp, decode_f32_mant_exp,
    decode_iq4_xs_subscales, decode_q4_k_scales_mins, eval_cold_expert_q4_ffn_slice,
    eval_cold_expert_q4_ffn_slice_multi_token, eval_cold_expert_q4_ffn_slice_q8_sb_multi_token,
    eval_cold_q4_rows_range, eval_cold_q4_rows_range_multi_token, eval_cold_q4_rows_range_q8_sb,
    eval_cold_q4_rows_range_q8_sb_multi_token, iq4_xs_block_weighted_dot_scalar,
    iq4_xs_dequantize_block_256, iq4_xs_quantize_block_256, iq4_xs_quantize_matrix,
    iq4_xs_row_dot_q24_40_scalar, is_cold_expert_q4_ffn_slice, pack_cold_expert_q4_ffn,
    pack_cold_expert_q4_ffn_prequantized, q24_40_term_from_f16_pair, q24_40_term_from_int_dot,
    q4_k_block_weighted_dots_scalar, q4_k_dequantize_block_256, q4_k_quantize_block_256,
    q4_k_quantize_matrix, q4_k_row_dot_q24_40_scalar, q4_packed_row_bytes, q4_quantize_rows_into,
    q4_superblock_bytes, quantize_f32_slice_to_q8_sb_into, scale_i128_to_q24_40_clamped,
    Q4SimdDispatcher, Q8SuperBlock256, F16_ONE_BITS,
};
pub use slab_store::{
    deserialize_dhslab02, serialize_dhslab02, serialize_dhslab02_with_topology,
    serialize_single_layer_dhslab02, ColdExpertBuildEntry, ElasticPoolController, EpochSlabStore,
    KvPrefixRing, L3SentinelBudget, LayerSuperSlabBuildEntry, LoadedSuperSlabGeneration,
    PoolDecision, SlabReadGuard, SlabStoreError, DEFAULT_SUPERSLAB_PLE_BYTES,
};
pub use sleep_bank::{
    decode_sleep_slot_payload, deserialize_dhsleep1_generation, encode_sleep_slot_payload_into,
    serialize_dhsleep1_generation, upsert_sleep_slot, EpochSleepBankStore, LoadedSleepGeneration,
    SleepBankAbFile, SleepBankError, SleepCommitReport, SleepGenerationSlot, SleepSlotUpsertOutcome,
    DEFAULT_SLEEP_BANK_FILENAME, LEGACY_SLEEP_BANK_FILENAME,
};
pub use universal_import::{
    detect_hf_model_family, emit_synthetic_dense_hf_fixture, emit_synthetic_qwen4_hf_fixture,
    import_huggingface_model, import_universal_source, DetectedModelFamily, ModelArchSidecar,
    UniversalImportOptions, UniversalImportReport, UniversalSourceReport,
};
pub use vision_stream::{
    build_vision_image_from_oracle_weights, convert_safetensors_vision_to_saebyeok,
    emit_deterministic_vision_fixture, VisionConversionReport, VisionModelConfig,
};
pub use vq_ffn_eval::eval_cold_expert_vq_ffn_slice;

