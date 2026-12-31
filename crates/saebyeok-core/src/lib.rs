#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure domain math, multimodal `PNG`/`JPEG`/`BMP`/`PPM` codecs, Planar `RHT_INT8` KV math,
//! speculative decoding & `TopPSamplerScratch`, Qwen3.6/Qwen4 reference policies, deterministic
//! CFG `ActionPacket` validator, and minimal JSON parser (`0` unsafe, `0` OS I/O, `0` external crates).

pub use saebyeok_contract;
pub use saebyeok_contract::WORKSPACE_VERSION;

pub mod backend_port;
pub mod cfg_validator;
pub mod deflate;
pub mod forward_oracle;
pub mod general_90tps;
pub mod host_planner;
pub mod image_codec;
pub mod jpeg_codec;
pub mod json_mini;
pub mod math;
pub mod motor_sleep;
#[cfg(feature = "desktop-motor")]
pub mod pointer_motion;
pub mod prompt_lookup;
pub mod qwen4_policy;
pub mod rht_math;
pub mod safetensors;
pub mod secret_redactor;
pub mod shortlist;
#[cfg(feature = "desktop-motor")]
pub mod solace;
pub mod speculation;
pub mod speculation_sampling;
pub mod thinking_split;
pub mod tokenizer;
pub mod tool_call_codec;
pub mod vision;

pub use backend_port::{
    BackendCapabilities, BackendChatMessage, BackendChatRole, BackendError, BackendFinishReason,
    BackendInferRequest, BackendInferResponse, BackendKind, BackendToolCall, BackendToolDef,
    InferenceBackendPort, ModelDescriptor, StreamTokenChunk, ToolChoicePolicy,
};
pub use cfg_validator::{
    validate_action_packet, CfgValidationError, MAX_MUTATE_PAYLOAD_BYTES,
    MAX_SCRATCH_PAYLOAD_BYTES,
};
pub use deflate::{adler32, inflate_zlib, MAX_PNG_DECOMPRESSED_BYTES};
pub use forward_oracle::{
    compute_mrope_cos_sin_f32, cosine_similarity_f32, deltanet_conv1d_silu_step_f32,
    fit_vq165_matrix_64, forward_reference_hidden_f32, forward_reference_token_f32,
    gated_deltanet_step_f32, gated_deltanet_step_f32_with_scratch,
    gated_deltanet_step_sigmoid_f32_with_scratch, gqa_attention_step_f32,
    gqa_attention_step_f32_with_scratch, matvec_f32, moe_top_k_weights_f32,
    moe_top_k_weights_into_f32, mrope_pair_axis, mrope_sections_for_half,
    partial_mrope_inplace_f32, partial_rope_inplace_f32, quantize_matrix_symmetric_i8,
    quantize_row_symmetric_i8, rmsnorm_f32, rmsnorm_multihead_f32, rmsnorm_multihead_inplace_f32,
    rope_inplace_f32, sample_token_f32, sample_token_top_p_f32,
    sample_token_top_p_full_sort_reference_f32, swiglu_f32, ReferenceAttentionWeights,
    ReferenceExpertWeights, ReferenceLayerWeights4L, ReferenceModelConfig, ReferenceModelState4L,
    ReferenceModelWeights4L, TopPSamplerScratch, MROPE_SECTIONS_QWEN36,
};
pub use general_90tps::{
    chunks_to_global_vq_slots, chunks_to_global_vq_slots_dynamic,
    compute_effective_vram_floor_mib_with_leases, compute_free_vram_floor_mib,
    compute_free_vram_floor_mib_pct, deltanet_step_2x2, dual_slot_deltanet_verify_and_commit_2x2,
    f32_to_q24_40, plan_dual_slot_deltanet_commit, plan_elastic_chunks, plan_elastic_chunks_capped,
    plan_elastic_chunks_dynamic, plan_elastic_chunks_with_leases, q24_40_cross_tier_reduce,
    q24_40_to_f32, round_robin_start_layer, static_hot_experts_dynamic,
    static_hot_experts_per_layer, vq165_exp_deterministic_f32, vq165_swiglu_elem_f32,
    wtinylfu_decay_shift_slice, wtinylfu_decay_window, wtinylfu_should_admit,
    BackgroundReclaimPolicy, CausalOnlineRidgeGate, CausalSuffixAutomatonDrafter,
    DeltaNetCommitAction, GlobalWTinyLfuTracker, ReclaimDecision, ReclaimSignals, VramLeaseEntry,
    VramLeaseError, VramLeaseTable, CHUNK_BYTES, CHUNK_MIB, CPU_ONLY_STEP_WCET_MS,
    DELTANET_S_STATE_STEP_COST_MS, GENERAL_90TPS_EXPERTS_PER_LAYER, GENERAL_90TPS_NUM_LAYERS,
    GENERAL_90TPS_TOTAL_ROUTED_EXPERTS, IQ4_XS_SLOTS_PER_CHUNK_GLOBAL, L3_ACTIVE_MAX_LEASE_MIB,
    MAX_ACTIVE_VRAM_LEASES, MAX_SLAB_CHUNKS, MAX_VRAM_HEADROOM_PCT, MAX_VRAM_LEASE_TTL_MS,
    MIN_VRAM_FLOOR_MIB, MIN_VRAM_HEADROOM_PCT, MIN_VRAM_LEASE_TTL_MS, Q24_40_FRAC_BITS,
    Q24_40_INV_SCALE_F64, Q24_40_MAX_TERMS, Q24_40_SCALE_F64, Q24_40_TERM_MAX_F32,
    Q24_40_TERM_MAX_I64, Q4_K_SLOTS_PER_CHUNK_GLOBAL, SAM_BIGRAM_BUCKET_DEPTH,
    SAM_DEFAULT_MAX_RING, SAM_DEFAULT_MAX_STATES, SLOTS_PER_CHUNK_GLOBAL, STEP_WCET_MS,
    VQFF_CANONICAL_2048_512_BYTES,
};
pub use host_planner::{
    default_companion_probe_urls, is_excluded_saebyeok_companion_endpoint,
    parse_endpoint_host_port, plan_host_execution, plan_host_execution_with_companion,
    verify_non_saebyeok_companion_identity, CompanionVerifyVerdict, ComputeBackendPlan,
    HostExecutionPlan, VerifiedCompanionKind, DEFAULT_LLAMA_SERVER_COMPANION_PORT,
    DEFAULT_OLLAMA_COMPANION_PORT, MAX_CPU_SIMD_RAM_AVAIL_PCT, MIN_CUDA_HETEROGENEOUS_VRAM_MIB,
    SAEBYEOK_RESERVED_BRIDGE_PORT, SAEBYEOK_RESERVED_OPENAI_PORT,
};
pub use image_codec::{
    decode_base64, decode_bmp_to_rgb24, decode_data_uri_image, decode_data_uri_payload,
    decode_image_bytes, decode_png_to_rgb24, encode_base64, encode_bmp_24, encode_png_rgb8,
    MAX_CODEC_IMAGE_DIM, PNG_SIGNATURE,
};
pub use jpeg_codec::{decode_jpeg_to_rgb24, encode_baseline_jpeg_rgb24, JPEG_SOI_MAGIC};
pub use json_mini::{
    json_escape_into, json_escape_str, parse_json, parse_json_strict_unique, validate_json_syntax,
    JsonError, JsonValue,
};
pub use math::{
    cacheblend_gpu_cost_ms, cacheblend_stitched_recall, cacheblend_stitching,
    colab_marginal_kl_distortion, decode_trit_code, dhslab_layout_efficiency, encode_trit,
    endocrine_controller_step, expected_accepted_tokens, gpu_sleep_power_fsm_step,
    gpu_sleep_power_fsm_step_with_params, l3_budget_clamp, l3_spill_ms, nvme_flush_fraction,
    pack_trits, pack_trits_into, page_read_fraction, pass_latency_ms, psi_yield_schedule,
    retina_emission_fraction, ridge_optimal_k, silu_f32, ternary_dot_i32, ternary_dot_packed_i32,
    unpack_trits_into, vq165_dot_packed_scalar_i32, vq165_gemv_scalar_f32, vq165_pack_row_into,
    vq165_packed_row_bytes, vq165_unpack_row_into, zipf_vram_hit_rate, CacheBlendMetrics,
    DhslabLayoutEfficiency, GpuSleepFsmDecision, LyapunovDeficitQueues, SplitMix64,
    CACHELINE_BYTES_U64, DHSLAB02_DESC_TABLE_BYTES, DHSLAB02_PLE_SLOT_BYTES,
    DHSLAB_MAX_SLABS_CEILING, HUGEPAGE_BYTES_U64, QWEN36_NUM_EXPERTS, QWEN36_NUM_LAYERS,
    QWEN36_ROUTED_TOTAL_PARAMS, TRIT_NEG1, TRIT_POS1, TRIT_RESERVED, TRIT_ZERO, VQ165_BLOCK_BYTES,
    VQ165_BLOCK_WEIGHTS,
};
pub use motor_sleep::{
    calibrate_conformal_anchor_tau_f32, contrastive_margin_loss_and_grad,
    contrastive_margin_loss_and_grad_into, cosine_margin_gate_f32, dhsleep1_geometry_triple,
    distill_sleep_micro_expert_slot_i8, eval_sleep_micro_expert_into_f32,
    evaluate_metacognitive_rollback, evaluate_motor_reflex_step, is_daehan_virtual_self_device,
    is_saebyeok_virtual_self_device, score_sleep_slot_utility, DistilledSleepSlotI8,
    MetacognitiveRollbackDecision, MotorReflexDecision,
};
#[cfg(feature = "desktop-motor")]
pub use pointer_motion::{
    clamp01, clamp_max_slots, clip_sprite_to_window, cubic_ease_out, enqueue_overlay_event,
    format_slot_pill_text, interpolate_duration, interpolate_steps, parse_max_slots,
    parse_overlay_actor_id, sanitize_badge, select_slot_index, smoothstep,
    thinking_breath_alpha_at, ClippedPlacement, DualRippleSample, GhostSample, HumanPointerGuard,
    LifecyclePhase, MotionProfileTimings, OverlayCore, OverlayEvent, OverlayKind, OverlaySlotPool,
    PacerStatus, PillMode, PillVisual, PointerMotionPacer, PureSlot, RingVisual, SlotChoice,
    SlotMeta, SpringCursor, YieldDecision, CLICK_SQUASH_MIN, CLICK_SQUASH_MS, DEFAULT_ACTOR_ID,
    DEFAULT_BETWEEN_ACTION_THRESHOLD_PX, DEFAULT_CO_USE_FAST_WINDOW_MS,
    DEFAULT_MID_ACTION_THRESHOLD_PX, DEFAULT_OVERLAY_SLOTS, DEFAULT_RAPID_SEQUENCE_WINDOW_MS,
    DEFAULT_SPRING_OMEGA, DEFAULT_THINKING_LABEL, DEFAULT_YIELD_COOLDOWN_MS, HARD_MAX_SLOTS,
    IDLE_FADE_MS, IDLE_HOLD_MS, MAX_ACTOR_ID_LEN, MAX_BADGE_CHARS, MAX_QUEUED_EVENTS,
    MIN_OVERLAY_SLOTS, MOTION_BLUR_MAX_TRAIL_PX, MOTION_BLUR_SAMPLES, MOTION_BLUR_SHUTTER_SEC,
    MOTION_BLUR_SPEED_THRESHOLD, REDACTED_MASK, RIPPLE_DURATION_MS, RIPPLE_INNER_DELAY_MS,
    SKIP_GLIDE_DISTANCE, THINKING_BREATH_ALPHA_MAX, THINKING_BREATH_ALPHA_MIN,
    THINKING_BREATH_PERIOD_MS, THINKING_DOT_STEP_MS, THINKING_HOLD_MS, TYPING_DOT_STEP_MS,
};
pub use prompt_lookup::{
    prompt_lookup_stats, PromptLookupRing, PromptLookupStats, PROMPT_LOOKUP_MAX_DRAFT,
    PROMPT_LOOKUP_MAX_NGRAM, PROMPT_LOOKUP_MIN_NGRAM, PROMPT_LOOKUP_WINDOW,
};
pub use qwen4_policy::{
    build_ple_layer_multipliers, estimate_qwen4_verify_step_ms, estimate_qwen4_verify_step_ms_v34,
    f64_to_f16_clamped_bits, nf4_nearest_code_idx, qsa_selected_token_count,
    qwen4_dual_slot_deltanet_commit, splitmix64_step, Hc4MixReference, Hc4ScalarOutput, Hc4Scratch,
    HybridGateDecision, HybridSamMtpGate, Nf4G32Quantizer, PleNgramHasher, PleNgramRowCoord,
    PleRamBudgetDecision, PleRamCachePolicy, Qwen4OnlineRidgePredictor, SpecDraftMode,
    CONSEC_ZERO_BACKOFF_LIMIT, FP16_MAX_F32, FP16_MAX_F64, MTP_1L_SHORTLIST_16K_DRAFT_MS,
    NF4_CODEBOOK_F64, NF4_MIDPOINTS_F64, OS_EMERGENCY_RESERVE_MIB, PLE_CACHE_SLOT_BYTES,
    PLE_HEADS_PER_NGRAM, PLE_MAX_CACHE_CAP_MIB, PLE_NGRAM_SIZE, PLE_PADDED_VOCAB_ROWS,
    PLE_ROWS_PER_SHARD, PLE_SHARDS, PLE_SUBARENA_QUANT_MIB, QSA_COMPRESS_RATIO, QSA_INDEXER_BUDGET,
    QWEN4_EOS_TOKEN_ID, QWEN4_HC_COUNT, QWEN4_HC_LOWRANK, QWEN4_HIDDEN_DIM, QWEN4_NUM_LAYERS,
    QWEN4_STEP_WCET_MS, QWEN4_TOP_K, QWEN4_VOCAB_SIZE, SAM_DRAFT_MS, SPLITMIX64_GAMMA,
};
pub use rht_math::{
    is_supported_rht_head_dim, planar_rht_kv_stats, rht_dequant_kv_slot_f32,
    rht_forward_inplace_f32, rht_inverse_inplace_f32, rht_push_kv_slot_f32,
    rht_rotated_gqa_step_f32, PlanarRhtKvLayer, PlanarRhtKvStats, RhtError, RhtSlotEncoding,
    RHT_FALLBACK_SCALE_SENTINEL,
};
pub use safetensors::{
    bf16_le_to_f32, decode_tensor_bytes_to_f32, dequantize_fp8_e4m3_scalar_branching_reference,
    dequantize_fp8_e4m3_subrange_to_f32, dequantize_fp8_e4m3_subrange_with_f32_scales,
    f16_le_to_f32, f32_to_bf16_le, fp8_e4m3_to_f32, fp8_e4m3fn_to_f32, fp8_e5m2_to_f32,
    parse_safetensors_header_bytes, parse_safetensors_header_prefix, u64_has_fp8_e4m3_nan,
    Fp8ScaleLayout, SafetensorsDtype, SafetensorsError, SafetensorsManifest, SafetensorsTensorMeta,
    FP8_E4M3_LUT_BITS, FP8_E5M2_LUT_BITS, MAX_SAFETENSORS_HEADER_BYTES,
};
pub use secret_redactor::{
    detect_secret_or_credential_pattern, redact_secrets, REDACTED_INPUT_MASK,
    SECRET_REDACTION_MARKER,
};
pub use shortlist::{
    build_universal_shortlist, build_universal_shortlist_for_tokenizer, SessionShortlistRing,
    ShortlistCap, UniversalShortlist, UniversalShortlistSpec, SESSION_SHORTLIST_DECAY_WINDOW,
    SHORTLIST_CAP_16K_SESSION_RING, SHORTLIST_CAP_16K_STATIC, SHORTLIST_CAP_16K_TOTAL,
    SHORTLIST_CAP_32K_SESSION_RING, SHORTLIST_CAP_32K_STATIC, SHORTLIST_CAP_32K_TOTAL,
};
#[cfg(feature = "desktop-motor")]
pub use solace::{
    build_solace_infer_request, build_solace_system_prompt, build_solace_tool_defs,
    build_solace_user_message, clamp_to_monitor_union, compile_solace_action_plan,
    is_self_solace_app, is_terminal_or_auth_app, is_untrusted_content_app,
    is_valid_modifier_keycode, is_valid_solace_keycode, lower_to_bounded_gui_ops,
    lower_to_desktop_client_ops, parse_solace_tool_calls, point_in_monitor_union, point_in_rect,
    rank_set_of_mark_elements, sanitize_atspi_text, segment_intersects_rect, validate_actor_id,
    SolaceApprovalError, SolaceFsmPlanOutcome, SolaceLoweringError, SolaceSessionFsm,
    SolaceValidationError, ALLOWED_MODIFIER_KEYCODES,
};
pub use speculation::{
    argmax_logits_f32, argmax_probs_f64, deltanet_sequential_s_state_cost_ms,
    expected_accepted_tokens_geometric_decay, leviathan_chen_emitted_distribution,
    leviathan_chen_residual_distribution, propose_next_speculative_drafts,
    propose_speculative_drafts, sam_peak_prob_allows_draft, sample_categorical_f64,
    sample_logits_extended_f32, sample_logits_extended_seeded_f32, softmax_probs_f64,
    softmax_probs_top_p_f64, speculative_accept_prob, speculative_verify_sam_point_mass_exact,
    speculative_verify_step_exact, xorshift64_unit_f64, DraftProposal, ExtendedSamplingParams,
    OnlineCostRatioSpecGate, SpeculationConfig, SpeculationDraftSource, SpeculativeStepOutcome,
    DEFAULT_MTP_DEPTH_DECAY_GAMMA, DEFAULT_SAM_DEPTH_DECAY_GAMMA, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
    DELTANET_SEQUENTIAL_S_STATE_COST_MS, EXPLORE_INTERVAL_ROUNDS, MAX_SPECULATIVE_VERIFY_WIDTH,
    SPEC_EMA_NEW_WEIGHT, SPEC_EMA_OLD_WEIGHT, SPEC_MIN_ROUND_MS, SPEC_ZERO_ACCEPT_STREAK_LIMIT,
};
pub use thinking_split::{split_thinking_and_content, ThinkingSplitDelta, ThinkingStreamSplitter};
pub use tokenizer::{
    build_byte_to_unicode, build_unicode_to_byte, check_stop_sequences,
    check_stop_sequences_incremental, extract_tool_calls, format_chatml_prompt,
    format_chatml_prompt_with_thinking, has_unclosed_tool_call, parse_structured_tool_calls,
    safe_utf8_slice, IncrementalTokenDecoder, StopMatchOutcome, TokenizerCodec, TokenizerError,
    CHATML_ENDOFTEXT, CHATML_IM_END, CHATML_IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE,
    TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN, TOOL_CALL_OPEN_XML,
};
pub use tool_call_codec::{
    format_multiturn_chatml_messages, parse_qwen_xml_tool_call,
    parse_structured_tool_calls_with_policy, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};
pub use vision::{
    add_bilinear_pos_embed_f32, apply_vision_rope_token_inplace_f32,
    compute_vision_2d_rope_cos_sin, erf_approx_f64, forward_vision_oracle_f32, gelu_exact_f32,
    gelu_pytorch_tanh_f32, layer_norm_f32, preprocess_image_to_patches,
    PreprocessedVisionPatches, RgbImage, VisionEncodedOutput, VisionOracleBlockWeights,
    VisionOracleConfig, VisionOracleWeights, MAX_PPM_IMAGE_DIM, MAX_PPM_IMAGE_PIXELS,
    MAX_VISION_IMAGE_DIM, VISION_LAYERNORM_EPS, VISION_ROPE_THETA,
};
