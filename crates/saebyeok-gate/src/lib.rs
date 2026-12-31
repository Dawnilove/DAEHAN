#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Isolated Ring-3 privileged transaction gate (`saebyeok-gated`):
//! physical channel separation, non-starving priority IPC (`preempt > approve > agent`),
//! monotonic `daemon_taint` lattice, closed `SafeExecSpec` CFG & `.git` RCE confinement,
//! seat-isolated Wayland & `< 10 ms` `evdev` spinal preemption, `< 240 ms` atomic process+WAL
//! metacognitive rollback with CRC32C-verified `Layer 39` `FailureEpisodeRecord` emission,
//! two-phase `TxJournal` WAL with reverse rollback & `.corrupt` quarantine, dual `256 MiB` +
//! count snapshot ring, canonical path confinement, and C11 Landlock ABI v4+ verification.

pub use saebyeok_contract::{
    BoundedGuiOp, FailureEpisodeRecord, MotorSurfaceMode, LINUX_BUS_VIRTUAL,
    SAEBYEOK_VIRTUAL_INPUT_PID, SAEBYEOK_VIRTUAL_INPUT_VID,
};
pub use saebyeok_core::WORKSPACE_VERSION;

pub mod cfg;
pub mod channel;
pub mod confinement;
pub mod crypto;
pub mod error;
pub mod gate;
pub mod ipc_server;
pub mod journal;
pub mod motor;
pub mod redteam;
pub mod storage;
pub mod taint;

pub use cfg::{
    parse_safe_exec_request, validate_cfg_arg_token, validate_safe_text, ActionPacket,
    AllowedDbusMethod, AllowedDbusService, DirectExecOutput, DirectExecPlan, FileMutationOp,
    SafeExecSpec, TelemetryKind, SAFE_EXEC_MAX_OUTPUT_BYTES, SAFE_EXEC_TIMEOUT,
};
pub use channel::{
    AgentChannel, ApprovalGate, ApprovalToken, ApproveChannel, ChannelKind, PendingApproval,
    AGENT_SOCK_PATH, APPROVE_SOCK_PATH, MAX_APPROVAL_TTL_MS, MAX_PENDING_APPROVALS,
};
pub use confinement::{
    is_forbidden_dot_git_segment, is_path_denied_by_landlock_policy, probe_landlock_helper_abi,
    strip_suid_sgid, sync_dir, verify_file_security_info, FileSecurityInfo, LandlockAbiStatus,
    SandboxRoot, LANDLOCK_DENIED_TOKENS,
};
pub use crypto::{
    crc32c, ct_eq, ct_eq_32, fill_os_random, from_hex_32, generate_ephemeral_key_32, hmac_sha256,
    load_hmac_key_file_strict, sha256, to_hex, Sha256,
};
pub use error::GateError;
pub use gate::{GateOutcome, SaebyeokGate, MAX_GATE_SESSIONS};
pub use ipc_server::{
    decode_rpc_request, decode_rpc_response, encode_rpc_request, encode_rpc_response,
    read_ipc_frame, run_gate_server, run_gate_server_with_shutdown, sd_notify_state,
    write_ipc_frame, GateRpcRequest, GateRpcResponse, GateServerConfig, GateServerSummary,
    GateSocketClient, RollbackExecutionReceipt, GATE_IPC_DEFAULT_TIMEOUT_MS, GATE_IPC_MAGIC,
    GATE_IPC_MAX_PAYLOAD_BYTES, GATE_IPC_SERVER_FRAME_DEADLINE_MS, GATE_IPC_TICK_MS,
    GATE_IPC_WATCHDOG_INTERVAL_MS,
};
pub use journal::{
    CommitReceipt, PostImageRecord, RecoveryReport, SimulatedCrashPoint, TxJournal, TxPhase,
    TxRecord,
};
pub use motor::{
    ActionOutcomeTelemetry, ActuatorHelperActuationReply, ActuatorHelperBridge,
    ActuatorHelperStatus, EvdevInputEvent, GuiMotorSpec, MetacognitiveRollbackReport,
    MotorExecReceipt, MotorSpinalController, PreemptEventReceipt, ProcessReapReport,
    VirtualProcessRegistry, ATOMIC_ROLLBACK_SLA_MS, DEFAULT_HOLDOFF_COOLDOWN_MS,
    DEFAULT_VIRT_WAYLAND_DISPLAY, HELPER_MAX_LINE_BYTES, HELPER_RPC_TIMEOUT, MAX_GUI_MOTOR_OPS,
    MAX_HOLDOFF_COOLDOWN_MS, MAX_TRACKED_PRESSED_KEYS, MOTOR_PREEMPT_SLA_MS,
    SHARED_PRIMARY_SEAT_ID, VIRT_WAYLAND_DISPLAY_PREFIX, VIRT_WAYLAND_SEAT_ID,
};
pub use redteam::{run_redteam_100_suite, RedTeamReport};
pub use storage::{
    check_enospc_and_inode_guard, is_safe_backup_basename, AtomicCowDirDriver, BtrfsCommandSpec,
    DiskQuotaSnapshot, HostStorageCaps, OverlayFsSpec, QuotaPolicy, RestoreReport, RollbackStorage,
    SnapshotEntry, SnapshotEntryKind, SnapshotHandle, StagingCleanupGuard, StorageDriverKind,
    DEFAULT_MAX_PINNED_SNAPSHOTS, DEFAULT_MAX_SNAPSHOTS, DEFAULT_MAX_SNAPSHOT_BYTES, MIN_FREE_PCT,
};
pub use taint::{
    ActionTier, GateSessionState, TaintSource, TaintTag, MAX_TAINT_HISTORY_PER_SESSION,
};
