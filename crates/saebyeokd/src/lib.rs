// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]
//! Unprivileged Ring-3 inference & PSI adaptive scheduler daemon (`saebyeokd`):
//! cacheline-aligned epoch-guarded IPC ring (`saebyeok-ipc`), sub-50 ms `PSI` closed-loop scheduler
//! with `ElasticHugePagePolicy`, Option A dual-daemon crash isolation, and 10,000-cycle soak engine.

pub use saebyeok_core::WORKSPACE_VERSION;

pub mod backend;
pub mod composable_engine;
pub mod daemon;
pub mod dual_daemon;
pub mod hippocampus;
pub mod inference;
pub mod ipc_ring;
pub mod lm_head_lora;
pub mod ple_overlap;
pub mod ppl_eval;
pub mod psi;
pub mod sensory_slots;
pub mod sentinel;
pub mod sleep_loop;
pub mod soak;
pub mod systemd_contract;
pub mod turn_helpers;
pub mod unified_engine;
pub mod watchdog_progress;

pub use backend::{
    build_tools_system_prompt, format_messages_for_template, NativeSaebyeokBackend,
};
pub use composable_engine::{
    ComposableTurnResult, ComposableV3Engine, ComposableV3Telemetry, UnifiedComposableEngine,
    UnifiedTurnReport,
};
pub use daemon::{
    load_rgb_image_file, run_resident_daemon, send_control_over_shared_ipc,
    send_large_prompt_over_shared_ipc, send_large_prompt_stream_over_shared_ipc,
    send_large_prompt_stream_over_shared_ipc_cancellable, send_prompt_over_shared_ipc,
    InjectedBackendSlot, ResidentDaemonConfig, ResidentDaemonSummary,
};
pub use dual_daemon::{run_dual_daemon_crash_isolation, CrashIsolationReport};
pub use hippocampus::{
    decode_and_verify_staged_record, discover_hippocampus_device,
    ensure_device_not_mounted_or_swap, execute_full_brain_token_step,
    execute_heterogeneous_token_step, prefetch_lookahead_pair, prefetch_lookahead_window,
    validate_raw_hippocampus_device_path, AdaptiveLookaheadPolicy, CoalescingWriteStagingRing,
    DailyTbwBudgetGuard, FullBrainStepError, FullBrainStepReport, HeterogeneousStepReport,
    HippocampusDeviceInfo, StagingFlushError, VolatileSensoryRing, COALESCE_EXTENT_BYTES,
    DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME, DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL,
    MAX_DAILY_NVME_WRITE_BYTES, MAX_LOOKAHEAD_FANOUT, MAX_REFLECTION_TURNS,
};
pub use inference::{
    read_host_meminfo_mib, serve_ipc_ring_turn, submit_prompt_over_ipc_ring,
    validate_tool_calls_in_text, BackgroundReclaimReport, HeterogeneousInferenceEngine,
    InferenceTurnReport, PromptTurnOptions, SleepBankTelemetry, TurnPhaseTimings,
};
pub use ipc_ring::{
    next_logical_ipc_client_id, pack_state_epoch, shared_ipc_ring_byte_len, unpack_state_epoch,
    validate_production_ring_path, ConsumedMessage, DaemonSlotLease, IpcError, IpcRing,
    IpcSlotHeader, ReapReport, SharedIpcRing, SlotState, SlotTicket, StreamClientAction,
    DEFAULT_IPC_RING_PATH, DEFAULT_SHARED_RING_SLOTS, MAX_SLOT_PAYLOAD, SHARED_IPC_RING_MAGIC,
    SUBMIT_DEADLINE_NS,
};
pub use lm_head_lora::{
    LmHeadLoraAdapter, LmHeadLoraConfig, DEFAULT_LM_HEAD_LORA_ENV, LEGACY_LM_HEAD_LORA_ENV,
};
pub use ple_overlap::{active_ple_overlap_worker_count, PleOverlapWorker};
pub use ppl_eval::{
    compare_models_ppl_kld, compare_models_ppl_kld_with_kv_quant, eval_model_ppl,
    eval_model_ppl_with_kv_quant, kl_divergence_from_log_probs, ModelPplReport,
    PplCompareDomainMetrics, PplCompareReport, PplDomainMetrics, DEFAULT_PPL_EVAL_CORPUS,
    DEFAULT_PPL_MAX_TOKENS_PER_DOMAIN, V34_PPL_DELTA_GATE_PCT,
};
pub use psi::{
    fg_p99_tail_inflation_ms, parse_proc_pressure, read_live_linux_psi, ElasticHugePagePolicy,
    PsiControlDecision, PsiSample, PsiScheduler,
};
pub use saebyeok_contract::SLOT_OFF_CANCEL_EPOCH;
pub use sensory_slots::{
    derive_multi_sensory_ring_path, parse_sensory_uri, resolve_sensory_slot_name,
    validate_sensory_slot_name, MultiSlotSensoryRing, SensoryFrameSnapshot, SensoryRingError,
    DEFAULT_MULTI_SENSORY_FRAME_CAPACITY, DEFAULT_MULTI_SENSORY_RING_FILENAME,
    DEFAULT_SENSORY_SLOT_NAMES, SENSORY_MAX_SLOT_PAYLOAD_BYTES, SENSORY_MULTI_MAX_SLOTS,
    SENSORY_MULTI_RING_MAGIC, SENSORY_MULTI_RING_VERSION, SENSORY_SLOT_NAME_MAX_BYTES,
};
pub use sentinel::{
    FovealRoi, SensorySentinel, SentinelDecision, SharedSensoryRing,
    DEFAULT_SENSORY_FRAME_CAPACITY, SHARED_SENSORY_RING_MAGIC,
};
pub use sleep_loop::{
    ClosedLoopSleepCoordinator, LiveGateDispatchReceipt, MotorRollbackExecutionReport,
    MotorStepRequest, SleepConsolidationReport, DEFAULT_ANCHOR_CAPACITY,
    DEFAULT_EPISODE_QUEUE_CAPACITY, ROLLBACK_SLA_MS,
};
pub use soak::{run_soak_test, SoakConfig, SoakReport};
pub use systemd_contract::{validate_dual_daemon_oom_priority, SystemdServiceContract};
pub use turn_helpers::{
    evaluate_resident_idle_reclaim, IncrementalUtf8StreamDecoder, TurnExecutionHooks,
};
pub use watchdog_progress::{LongOpProgressGuard, ProgressWatchdog, ProgressWatchdogState};
