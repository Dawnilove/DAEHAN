#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure wire schemas, canonical `DHSLAB02` Layer SuperSlab headers, capability/taint types,
//! GPU power/endocrine contracts, IPC headers, GGUF/W4 architecture contracts, `v3.5` telemetry,
//! Linux/NVIDIA host profiles, and pure-Rust Slicing-by-8 CRC32C / SHA-256 / HMAC-SHA256
//! primitives (`0` unsafe, `0` OS I/O).

pub const WORKSPACE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod arch_spec;
pub mod crypto;
pub mod gguf;
pub mod host_profile;
pub mod hot_format;
pub mod ipc;
pub mod net;
pub mod ple_format;
pub mod slab_format;
pub mod sleep_format;
#[cfg(feature = "desktop-motor")]
pub mod solace;
mod tensor_table_common;
pub mod types;
pub mod v35_telemetry;
pub mod vision_format;

pub use arch_spec::{
    validate_cold_expert_q4_ffn_slice, ColdExpertQ4FfnHeader, NormKind, RopeKind, WeightQuantKind,
    COLD_EXPERT_Q4_FFN_HEADER_SIZE, COLD_EXPERT_Q4_FFN_MAGIC,
    IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES, IQ4_XS_LUT_CENTROIDS_I8, IQ4_XS_SLOTS_PER_64MIB_CHUNK,
    IQ4_XS_SUPERBLOCK_BYTES, Q4_EXPERT_CACHE_CHUNK_BYTES, Q4_K_CANONICAL_2048_512_EXPERT_BYTES,
    Q4_K_SLOTS_PER_64MIB_CHUNK, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};
pub use crypto::{
    crc32c, crc32c_update, crc32c_update_scalar_1b, ct_eq, hmac_sha256, hmac_sha256_hex, sha256,
    sha256_hex, to_hex_lower, Sha256,
};
pub use gguf::{
    validate_gguf_header_preamble, GgmlType, GgufArchFamily, GgufContractError, GgufFileSummary,
    GgufTensorSummary, GgufValueType, ModelRegistryEntry, ModelRegistryManifest, ModelSourceFormat,
    GGUF_DEFAULT_ALIGNMENT, GGUF_HEADER_PREAMBLE_BYTES, GGUF_MAGIC, GGUF_MAX_METADATA_KV_COUNT,
    GGUF_MAX_STRING_BYTES, GGUF_MAX_TENSOR_COUNT, GGUF_MAX_TENSOR_DIMS, GGUF_VERSION_V2,
    GGUF_VERSION_V3,
};
pub use host_profile::{
    CpuIsaTier, DisplayServerKind, GpuDeviceSummary, GpuVendorKind, HippocampusTier, HostProfile,
    HostProfileError, MonitorRect, HIPPOCAMPUS_ARENA_ALIGN_BYTES, HOST_PROFILE_SCHEMA_VERSION,
    LINUX_BTRFS_SUPER_MAGIC, LINUX_FS_NOCOW_FL, MAX_MONITORS,
};
pub use hot_format::{
    compute_hot_gpu_upload_end, compute_hot_tensor_payload_crc32c,
    validate_cold_expert_vq_ffn_slice, validate_hot_weights_image, validate_hot_weights_metadata,
    AttentionKind, ChatTemplateKind, ColdExpertVqFfnHeader, FfnKind, HotFormatError,
    HotTensorDescriptor, HotTensorDtype, HotTensorDtypeV3, HotTensorRole, HotTensorRoleExt,
    HotTensorRoleV3, HotWeightsHeader, ModelArchSpec, ResidualKind,
    COLD_EXPERT_VQ_FFN_HEADER_SIZE, COLD_EXPERT_VQ_FFN_MAGIC, HOT_LAYER_GLOBAL, HOT_PAYLOAD_ALIGN,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, MAX_CONV_KERNEL_DIM,
    SAEBYEOK_HOT_ABI_VERSION, SAEBYEOK_HOT_ABI_VERSION_V3, SAEBYEOK_HOT_MAGIC,
    VQ165_CODEBOOK_BYTES,
};
pub use ipc::{
    encode_message_frames, peek_ipc_magic, IpcControlOp, IpcControlPacket, IpcFrameAssembler,
    IpcFrameHeader, IpcFrameKind, IpcFramePacket, IpcLargePromptPayload, IpcLargeResponsePayload,
    IpcPacketError, IpcPromptPacket, IpcResponsePacket, IpcSlotHeader, IpcStreamDeltaPacket,
    IPC_CONTROL_MAGIC, IPC_FINISH_REASON_ERROR, IPC_FRAME_FLAG_CANCELLED, IPC_FRAME_FLAG_ERROR,
    IPC_FRAME_FLAG_HAS_TOOL_CALL, IPC_FRAME_FLAG_STREAM_DELTA, IPC_FRAME_FLAG_STREAM_FINAL,
    IPC_FRAME_FLAG_TAINTED, IPC_FRAME_FLAG_USE_SENSORY_RING, IPC_FRAME_HEADER_BYTES,
    IPC_FRAME_MAGIC, IPC_FRAME_MAX_PAYLOAD_BYTES, IPC_FRAME_VALID_FLAGS_MASK,
    IPC_MAX_FRAMES_PER_MESSAGE, IPC_MAX_MESSAGE_BYTES, IPC_MAX_SENSORY_SLOTS,
    IPC_MAX_SENSORY_SLOT_NAME_BYTES, IPC_MAX_STOP_SEQUENCES, IPC_PACKET_MAX_BYTES,
    IPC_PACKET_VERSION, IPC_PROMPT_MAGIC, IPC_RESPONSE_MAGIC, IPC_SLOT_FREE, IPC_SLOT_HEADER_SIZE,
    IPC_SLOT_QUARANTINED, IPC_SLOT_READING, IPC_SLOT_READY, IPC_SLOT_WRITING,
    IPC_STREAM_CHUNK_MAGIC, IPC_STREAM_DELTA_HEADER_BYTES, IPC_STREAM_DELTA_MAX_BYTES,
    IPC_STREAM_FLAG_ERROR, IPC_STREAM_FLAG_HAS_TOKEN_ID, IPC_STREAM_FLAG_IS_FINAL,
    IPC_STREAM_VALID_FLAGS_MASK, LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS,
    LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE, LARGE_PROMPT_VALID_FLAGS_MASK,
    LARGE_RESPONSE_FLAG_ERROR, LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS, LARGE_RESPONSE_FLAG_TAINTED,
    LARGE_RESPONSE_VALID_FLAGS_MASK, MAX_SLOT_PAYLOAD, PROMPT_FLAG_USE_SENSORY_RING,
    RESPONSE_FLAG_HAS_TOOL_CALL, SLOT_OFF_CANCEL_EPOCH,
};
pub use net::{
    is_bind_port_allowed, DEFAULT_NOVA_L3_EDGE_PORT, DEFAULT_OPENAI_GATEWAY_PORT,
    FORBIDDEN_BIND_PORTS, ROS2_STATION_DOMAIN_ID,
};
pub use ple_format::{
    encode_ple_shard_table, finalize_ple_sector, ple_row_disk_location, validate_ple_image,
    validate_ple_metadata, validate_ple_sector_bytes, PleFileHeader, PleFormatError, PleQuantKind,
    PleRowDiskLocation, PleSectorTrailer, PleShardDescriptor, PLE_CANONICAL_ROWS_PER_SHARD,
    PLE_CANONICAL_TOTAL_ROWS, PLE_HEADER_BYTES, PLE_HEAD_DIM, PLE_I8_ROWS_PER_SECTOR,
    PLE_I8_ROW_BYTES, PLE_MAX_ROW_BYTES, PLE_NF4_CODEBOOK_F32, PLE_NF4_G32_ROWS_PER_SECTOR,
    PLE_NF4_G32_ROW_BYTES, PLE_NUM_SHARDS, PLE_PAYLOAD_OFFSET_BYTES, PLE_QWEN4_HEAD_OFFSETS,
    PLE_QWEN4_HEAD_VOCAB_SIZES, PLE_QWEN4_LAYER_MULTIPLIERS, PLE_SECTOR_BYTES,
    PLE_SECTOR_TRAILER_BYTES, PLE_SECTOR_TRAILER_MAGIC, PLE_SECTOR_TRAILER_OFFSET,
    PLE_SHARD_DESCRIPTOR_SIZE, PLE_SHARD_TABLE_BYTES, PLE_TOTAL_HEADS, SAEBYEOK_PLE_ABI_VERSION,
    SAEBYEOK_PLE_MAGIC,
};
pub use slab_format::{
    decode_q16, encode_q16, is_valid_expert_quant_format, validate_layer_superslab_metadata,
    validate_superslab_descriptors, validate_superslab_image, DeltaNetFooterSummary,
    ExpertSubSlice, LayerSuperSlabDescriptor, ModelTopologySpec, SlabValidationError,
    SuperSlabHeader, DEFAULT_ACTIVATION_ELEM_BYTES, DEFAULT_ACTIVE_TOP_K,
    DEFAULT_EXPERT_INTERMEDIATE_DIM, DEFAULT_MODEL_HIDDEN_DIM, DEFAULT_PLE_SLOT_BYTES,
    DELTANET_FOOTER_MAGIC, DELTANET_FOOTER_SIZE, EXPERT_SUBSLICE_SIZE,
    LAYER_SUPERSLAB_DESCRIPTOR_SIZE, MAX_EXPERTS_PER_LAYER, MAX_HIDDEN_DIM, MAX_INTERMEDIATE_DIM,
    MAX_LAYERS, MAX_LAYER_ACTIVATION_BYTES, MAX_PLE_SLOT_BYTES, QUANT_FORMAT_IQ4_XS_4_25B,
    QUANT_FORMAT_Q4_K_4_50B, QUANT_FORMAT_TERNARY_PACKED_1_58B, QUANT_FORMAT_TERNARY_TILED_1_58B,
    QUANT_FORMAT_VQ_1_65B, SAEBYEOK_SLAB_ABI_VERSION, SAEBYEOK_SLAB_MAGIC, SUBSLICE_ALIGN_BYTES,
    SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT, SUPERSLAB_ALIGN_BYTES, SUPERSLAB_HEADER_SIZE,
};
pub use sleep_format::{
    dhsleep1_bank_byte_geometry, dhsleep1_slot_payload_bytes, validate_sleep_bank_image,
    BoundedGuiOp, FailureEpisodeRecord, MotorSurfaceMode, SleepBankGeometry, SleepBankHeader,
    SleepFormatError, SleepSlotDescriptor, DEFAULT_SLEEP_MICRO_RANK, LINUX_BUS_VIRTUAL,
    MAX_SLEEP_MICRO_EXPERTS, SAEBYEOK_SLEEP_ABI_VERSION, SAEBYEOK_SLEEP_MAGIC,
    SAEBYEOK_VIRTUAL_INPUT_PID, SAEBYEOK_VIRTUAL_INPUT_VID, SLEEP_BANK_HEADER_SIZE,
    SLEEP_EXTENT_ALIGN_BYTES, SLEEP_PAYLOAD_ALIGN_BYTES, SLEEP_QUANT_I8_ROW_SCALE,
    SLEEP_SLOT_DESCRIPTOR_SIZE,
};
#[cfg(feature = "desktop-motor")]
pub use solace::{
    parse_hex_16, parse_hex_32, validate_solace_actor_id, SolaceActionIntent, SolaceActionPlan,
    SolaceApproveRequest, SolaceApproveResponse, SolaceCancelResponse, SolaceDesktopExecOp,
    SolaceElementRef, SolaceMode, SolaceMotionProfile, SolaceOverlayOp, SolacePlanRequest,
    SolacePlanResponse, SolaceRiskTier, SolaceRollbackResponse, SolaceSessionState,
    SolaceStatusResponse, SOLACE_APPROVAL_TTL_MS, SOLACE_COORD_MAX_PX, SOLACE_DEFAULT_ACTOR_ID,
    SOLACE_MAX_ACTOR_ID_LEN, SOLACE_MAX_BOUNDED_OPS, SOLACE_MAX_ELEMENTS, SOLACE_MAX_GOAL_BYTES,
    SOLACE_MAX_KEY_MODIFIERS, SOLACE_MAX_LABEL_CHARS, SOLACE_MAX_MONITORS, SOLACE_MAX_PLAN_STEPS,
    SOLACE_MAX_SCROLL_DELTA, SOLACE_MAX_TYPE_TEXT_CHARS, SOLACE_REDACTED_MASK,
};
pub use types::{
    ActionPacket, CapabilityTier, ElasticHugePagePolicy, EndocrineControlAction, GateSessionState,
    GpuDeviceCaps, GpuPowerState, HardwareProfile, HugePagePoolMode, PendingApproval,
    PreImageEntry, PsiSample, SafeExecSpec, TaintTag,
};
pub use v35_telemetry::{
    compute_sol_pct, rht_sign_f32, GatewayHealthSnapshot, KvQuantMode, OpenAiErrorCode,
    PtxKernelJitAttr, SolPctReport, SpecWidthBucket, TurnTimingsReport, MAX_HOT_PTX_KERNEL_REGS,
    RHT_EXTREME_EXP_THRESHOLD_F32, RHT_EXTREME_POSTSCALE_F32, RHT_EXTREME_PRESCALE_F32,
    RHT_SIGN_MASK_512, RHT_SUPPORTED_HEAD_DIMS,
};
pub use vision_format::{
    compute_vision_tensor_payload_crc32c, validate_vision_weights_image,
    validate_vision_weights_metadata, VisionFormatError, VisionTensorDescriptor, VisionTensorRole,
    VisionWeightsHeader, QWEN36_IMAGE_TOKEN_ID, QWEN36_VISION_END_TOKEN_ID,
    QWEN36_VISION_START_TOKEN_ID, SAEBYEOK_VIS_ABI_VERSION, SAEBYEOK_VIS_MAGIC,
    VISION_FLAG_USE_POSTSHUFFLE_NORM, VISION_LAYER_GLOBAL, VISION_PAYLOAD_ALIGN,
    VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
