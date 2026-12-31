// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Two-phase `TxJournal` WAL manager backed by `AtomicCowDirDriver` (`#![forbid(unsafe_code)]`):
//! - Immediate automatic reverse rollback on mid-batch mutation errors (`GATE-10`)
//! - Fail-closed `journal_faulted` latch if mid-batch rollback itself encounters I/O corruption
//! - Dual count (`<= 32`) + byte (`<= 256 MiB`) snapshot ring eviction AFTER free-disk guard
//! - Durable `PINNED=1`, `OWNER_SESSION`, and `reverted.json` persistence (`GATE-24`)
//! - Surgical single-transaction open recovery (`recover_one`) and corrupt WAL `.corrupt` quarantine

mod codec;
mod recovery;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use crate::cfg::FileMutationOp;
use crate::confinement::{strip_suid_sgid, sync_dir, FileSecurityInfo, SandboxRoot};
use crate::crypto::sha256;
use crate::error::GateError;
use crate::storage::{
    check_enospc_and_inode_guard, AtomicCowDirDriver, DiskQuotaSnapshot, QuotaPolicy,
    RollbackStorage, SnapshotEntry, StagingCleanupGuard,
};

use self::codec::{
    deserialize_tx_record, serialize_post_images, serialize_tx_record, write_wal_file,
    MAX_REVERTED_HISTORY,
};

/// Phase of a two-phase `TxJournal` transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxPhase {
    Prep,
    Open,
    Committed,
    Reverted,
}

/// Recorded post-mutation image for safe explicit undo verification (`[B4]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostImageRecord {
    pub rel_path: String,
    pub existed_after: bool,
    pub post_sha256: Option<[u8; 32]>,
    pub post_mode: Option<u32>,
}

/// Persistent transaction WAL record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxRecord {
    pub tx_id: String,
    pub snapshot_id: String,
    pub phase: TxPhase,
    pub pinned: bool,
    pub snapshot_bytes: u64,
    pub created_mono_ms: u64,
    pub entries: Vec<SnapshotEntry>,
    pub post_images: Vec<PostImageRecord>,
}

/// Result returned when a transaction commits cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitReceipt {
    pub tx_id: String,
    pub snapshot_id: String,
    pub snapshot_bytes: u64,
    pub mutated_count: usize,
}

/// Summary produced by startup / `saebyeokd`-disconnect crash recovery (`< 1 s` SLO).
#[derive(Debug, Clone, PartialEq)]
pub struct RecoveryReport {
    pub cleaned_prep: usize,
    pub reverted_open: usize,
    pub restored_existed: usize,
    pub unlinked_created: usize,
    pub loaded_committed: usize,
    pub elapsed_ms: f64,
}

/// Injection point for deterministic crash-isolation testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulatedCrashPoint {
    AfterPrepBeforeOpen,
    AfterOpenBeforeMutate,
    AfterHalfMutateBeforeCommit,
    AfterFullMutateBeforeCommit,
}

/// Two-phase `TxJournal` WAL manager backed by `AtomicCowDirDriver` (`#![forbid(unsafe_code)]`).
pub struct TxJournal {
    pub(super) journal_dir: PathBuf,
    pub(super) driver: AtomicCowDirDriver,
    pub(super) policy: QuotaPolicy,
    pub(super) quota_telemetry: DiskQuotaSnapshot,
    pub(super) strict_fsync: bool,
    pub(super) ring: VecDeque<TxRecord>,
    pub(super) tx_owners: HashMap<String, String>,
    pub(super) cumulative_snapshot_bytes: u64,
    pub(super) tx_counter: u64,
    pub(super) reverted_history: VecDeque<String>,
    pub(super) journal_faulted: bool,
}

impl TxJournal {
    pub fn open(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        policy: QuotaPolicy,
    ) -> Result<Self, GateError> {
        let sandbox = SandboxRoot::new(sandbox_root)?;
        let state = state_root.as_ref().to_path_buf();
        let journal_dir = state.join("journal");
        let snapshots_dir = state.join("snapshots");
        fs::create_dir_all(&journal_dir)?;
        fs::create_dir_all(&snapshots_dir)?;
        let driver = AtomicCowDirDriver::new(sandbox, snapshots_dir)?;

        let mut j = Self {
            journal_dir,
            driver,
            policy,
            quota_telemetry: DiskQuotaSnapshot::healthy_default(),
            strict_fsync: true,
            ring: VecDeque::new(),
            tx_owners: HashMap::new(),
            cumulative_snapshot_bytes: 0,
            tx_counter: 0,
            reverted_history: VecDeque::new(),
            journal_faulted: false,
        };
        let _ = j.recover_on_startup()?;
        Ok(j)
    }

    pub fn set_quota_telemetry(&mut self, quota: DiskQuotaSnapshot) {
        self.quota_telemetry = quota;
    }

    pub fn set_strict_fsync(&mut self, strict: bool) {
        self.strict_fsync = strict;
    }

    #[must_use]
    pub fn is_faulted(&self) -> bool {
        self.journal_faulted
    }

    #[must_use]
    pub fn sandbox(&self) -> &SandboxRoot {
        self.driver.sandbox()
    }

    #[must_use]
    pub fn journal_dir(&self) -> &Path {
        &self.journal_dir
    }

    #[must_use]
    pub fn active_snapshot_count(&self) -> usize {
        self.ring.len()
    }

    #[must_use]
    pub fn pinned_snapshot_count(&self) -> usize {
        self.ring.iter().filter(|r| r.pinned).count()
    }

    #[must_use]
    pub fn cumulative_snapshot_bytes(&self) -> u64 {
        self.cumulative_snapshot_bytes
    }

    #[must_use]
    pub fn policy(&self) -> &QuotaPolicy {
        &self.policy
    }

    /// Returns the recorded owning `session_id` for a committed or `.open` transaction, if any.
    #[must_use]
    pub fn tx_owner_session(&self, tx_id: &str) -> Option<String> {
        if let Some(owner) = self.tx_owners.get(tx_id) {
            return Some(owner.clone());
        }
        let open_path = self.journal_dir.join(format!("{tx_id}.open"));
        let content = fs::read_to_string(open_path).ok()?;
        let (_, owner_opt) = deserialize_tx_record(&content, TxPhase::Open).ok()?;
        owner_opt
    }

    #[must_use]
    pub fn find_committed_entries(
        &self,
        tx_id: &str,
        snapshot_id: &str,
    ) -> Option<Vec<SnapshotEntry>> {
        self.ring
            .iter()
            .find(|r| r.tx_id == tx_id && r.snapshot_id == snapshot_id)
            .map(|r| r.entries.clone())
    }

    #[must_use]
    pub fn find_open_entries_on_disk(&self, tx_id: &str) -> Option<Vec<SnapshotEntry>> {
        let open_path = self.journal_dir.join(format!("{tx_id}.open"));
        let content = fs::read_to_string(&open_path).ok()?;
        let (rec, _) = deserialize_tx_record(&content, TxPhase::Open).ok()?;
        Some(rec.entries)
    }

    /// Pins an existing committed snapshot (bounded by `max_pinned_snapshots <= 8`) and
    /// atomically persists `PINNED=1` to its `.committed` WAL file (`GATE-24`).
    pub fn pin_snapshot(&mut self, tx_id: &str) -> Result<(), GateError> {
        let already_pinned = self
            .ring
            .iter()
            .find(|r| r.tx_id == tx_id)
            .map(|r| r.pinned)
            .ok_or_else(|| GateError::JournalError(format!("unknown tx_id '{tx_id}'")))?;
        if already_pinned {
            return Ok(());
        }
        if self.pinned_snapshot_count() >= self.policy.max_pinned_snapshots {
            return Err(GateError::QuotaExceeded(format!(
                "max_pinned_snapshots ({}) reached",
                self.policy.max_pinned_snapshots
            )));
        }
        let updated_rec = {
            let rec = self
                .ring
                .iter_mut()
                .find(|r| r.tx_id == tx_id)
                .ok_or_else(|| GateError::JournalError(format!("unknown tx_id '{tx_id}'")))?;
            rec.pinned = true;
            rec.clone()
        };
        let owner = self.tx_owners.get(tx_id).map(String::as_str);
        let committed_path = self.journal_dir.join(format!("{tx_id}.committed"));
        let tmp_path = self.journal_dir.join(format!("{tx_id}.committed.pin_tmp"));
        write_wal_file(
            &tmp_path,
            &serialize_tx_record(&updated_rec, owner),
            self.strict_fsync,
        )?;
        fs::rename(&tmp_path, &committed_path)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        Ok(())
    }

    pub fn execute_transaction(
        &mut self,
        ops: &[FileMutationOp],
        now_mono_ms: u64,
    ) -> Result<CommitReceipt, GateError> {
        self.execute_transaction_with_fault(ops, now_mono_ms, None)
    }

    pub fn execute_transaction_for_session(
        &mut self,
        owner_session_id: Option<&str>,
        ops: &[FileMutationOp],
        now_mono_ms: u64,
    ) -> Result<CommitReceipt, GateError> {
        self.execute_transaction_internal(owner_session_id, ops, now_mono_ms, None)
    }

    pub fn execute_transaction_with_fault(
        &mut self,
        ops: &[FileMutationOp],
        now_mono_ms: u64,
        crash_at: Option<SimulatedCrashPoint>,
    ) -> Result<CommitReceipt, GateError> {
        self.execute_transaction_internal(None, ops, now_mono_ms, crash_at)
    }

    fn execute_transaction_internal(
        &mut self,
        owner_session_id: Option<&str>,
        ops: &[FileMutationOp],
        now_mono_ms: u64,
        crash_at: Option<SimulatedCrashPoint>,
    ) -> Result<CommitReceipt, GateError> {
        if self.journal_faulted {
            return Err(GateError::JournalError(
                "TxJournal is latched in faulted state after an unrecoverable rollback failure"
                    .into(),
            ));
        }
        if ops.is_empty() {
            return Err(GateError::InvalidCfg("empty transaction ops".into()));
        }

        let mut seen = HashSet::new();
        let mut rel_targets = Vec::new();
        let mut projected_pre_bytes = 0u64;
        let mut projected_write_bytes = 0u64;
        for op in ops {
            let (rel, extra_bytes) = match op {
                FileMutationOp::WriteFile {
                    rel_path, contents, ..
                } => (rel_path.as_str(), contents.len() as u64),
                FileMutationOp::DeleteFile { rel_path } => (rel_path.as_str(), 0u64),
            };
            let confined = self.driver.sandbox().confine_relative(rel, true)?;
            if seen.insert(rel.to_string()) {
                if let Ok(meta) = fs::symlink_metadata(&confined) {
                    projected_pre_bytes = projected_pre_bytes.saturating_add(meta.len());
                }
                rel_targets.push(rel.to_string());
            }
            projected_write_bytes = projected_write_bytes.saturating_add(extra_bytes);
        }

        let projected_inodes = (rel_targets.len() as u64).saturating_add(3);
        let peak_quota = DiskQuotaSnapshot {
            free_bytes: self
                .quota_telemetry
                .free_bytes
                .saturating_sub(projected_write_bytes),
            ..self.quota_telemetry
        };

        // 1. Pre-check disk free bytes/inodes & single-tx snapshot cap BEFORE evicting ring entries!
        check_enospc_and_inode_guard(
            &peak_quota,
            0,
            projected_pre_bytes,
            projected_inodes,
            &self.policy,
        )?;

        // 2. Evict oldest unpinned snapshots by BOTH count (`<= 32`) AND cumulative bytes (`<= 256 MiB`).
        self.ensure_ring_capacity(projected_pre_bytes)?;

        // 3. Verify combined ring + projected snapshot bytes & peak free disk space.
        check_enospc_and_inode_guard(
            &peak_quota,
            self.cumulative_snapshot_bytes,
            projected_pre_bytes,
            projected_inodes,
            &self.policy,
        )?;

        self.tx_counter = self.tx_counter.saturating_add(1);
        let tx_id = format!("tx_{now_mono_ms}_{:06}", self.tx_counter);
        let snapshot_id = format!("snap_{now_mono_ms}_{:06}", self.tx_counter);

        let prep_path = self.journal_dir.join(format!("{tx_id}.prep"));
        let open_path = self.journal_dir.join(format!("{tx_id}.open"));
        let post_path = self.journal_dir.join(format!("{tx_id}.post"));
        let committed_path = self.journal_dir.join(format!("{tx_id}.committed"));

        let mut prep_guard = StagingCleanupGuard::new(prep_path.clone());

        let initial_rec = TxRecord {
            tx_id: tx_id.clone(),
            snapshot_id: snapshot_id.clone(),
            phase: TxPhase::Prep,
            pinned: false,
            snapshot_bytes: 0,
            created_mono_ms: now_mono_ms,
            entries: Vec::new(),
            post_images: Vec::new(),
        };
        write_wal_file(
            &prep_path,
            &serialize_tx_record(&initial_rec, owner_session_id),
            self.strict_fsync,
        )?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }

        if crash_at == Some(SimulatedCrashPoint::AfterPrepBeforeOpen) {
            prep_guard.commit_keep();
            return Err(GateError::JournalError(
                "SIMULATED_CRASH: AfterPrepBeforeOpen".into(),
            ));
        }

        let snap_handle = self.driver.capture_snapshot(
            &tx_id,
            &snapshot_id,
            &rel_targets,
            self.strict_fsync,
        )?;
        let mut snap_dir_guard = StagingCleanupGuard::new(snap_handle.storage_dir.clone());

        self.ensure_ring_capacity(snap_handle.total_bytes)?;
        check_enospc_and_inode_guard(
            &self.quota_telemetry,
            self.cumulative_snapshot_bytes,
            snap_handle.total_bytes,
            projected_inodes,
            &self.policy,
        )?;

        let mut tx_rec = TxRecord {
            tx_id: tx_id.clone(),
            snapshot_id: snapshot_id.clone(),
            phase: TxPhase::Open,
            pinned: false,
            snapshot_bytes: snap_handle.total_bytes,
            created_mono_ms: now_mono_ms,
            entries: snap_handle.entries.clone(),
            post_images: Vec::new(),
        };

        write_wal_file(
            &prep_path,
            &serialize_tx_record(&tx_rec, owner_session_id),
            self.strict_fsync,
        )?;
        fs::rename(&prep_path, &open_path)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        prep_guard.commit_keep();
        snap_dir_guard.commit_keep();

        if crash_at == Some(SimulatedCrashPoint::AfterOpenBeforeMutate) {
            return Err(GateError::JournalError(
                "SIMULATED_CRASH: AfterOpenBeforeMutate".into(),
            ));
        }

        // Phase 2: Apply mutations; on any genuine mid-batch error, automatically revert in reverse order!
        let half = (ops.len() / 2).max(1);
        for (idx, op) in ops.iter().enumerate() {
            let step_res: Result<(), GateError> = match op {
                FileMutationOp::WriteFile {
                    rel_path,
                    contents,
                    mode,
                } => (|| {
                    let confined = self.driver.sandbox().confine_relative(rel_path, true)?;
                    AtomicCowDirDriver::atomic_write_file(
                        &confined,
                        contents,
                        *mode,
                        self.strict_fsync,
                    )
                })(),
                FileMutationOp::DeleteFile { rel_path } => (|| {
                    let confined = self.driver.sandbox().confine_relative(rel_path, true)?;
                    if let Ok(meta) = fs::symlink_metadata(&confined) {
                        let sec = FileSecurityInfo::from_metadata(&meta);
                        crate::confinement::verify_file_security_info(sec, rel_path)?;
                        fs::remove_file(&confined)?;
                        if self.strict_fsync {
                            if let Some(p) = confined.parent() {
                                sync_dir(p)?;
                            }
                        }
                    }
                    Ok(())
                })(),
            };
            if let Err(err) = step_res {
                match self.driver.restore_snapshot(&snap_handle, self.strict_fsync) {
                    Ok(_) => {
                        self.record_reverted_tx(&tx_id);
                        let _ = self.write_reverted_json_atomic();
                        let _ = fs::remove_file(&open_path);
                        let _ = fs::remove_file(&post_path);
                        let _ = self.driver.delete_snapshot(&snap_handle);
                        if self.strict_fsync {
                            let _ = sync_dir(&self.journal_dir);
                        }
                    }
                    Err(_) => {
                        self.journal_faulted = true;
                    }
                }
                return Err(err);
            }

            if crash_at == Some(SimulatedCrashPoint::AfterHalfMutateBeforeCommit)
                && idx + 1 == half
            {
                return Err(GateError::JournalError(
                    "SIMULATED_CRASH: AfterHalfMutateBeforeCommit".into(),
                ));
            }
        }

        if crash_at == Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit) {
            return Err(GateError::JournalError(
                "SIMULATED_CRASH: AfterFullMutateBeforeCommit".into(),
            ));
        }

        let mut post_images = Vec::with_capacity(rel_targets.len());
        for rel in &rel_targets {
            let confined = self.driver.sandbox().confine_relative(rel, true)?;
            if confined.exists() {
                let meta = fs::symlink_metadata(&confined)?;
                let sec = FileSecurityInfo::from_metadata(&meta);
                let data = fs::read(&confined)?;
                post_images.push(PostImageRecord {
                    rel_path: rel.clone(),
                    existed_after: true,
                    post_sha256: Some(sha256(&data)),
                    post_mode: Some(strip_suid_sgid(sec.mode) & 0o777),
                });
            } else {
                post_images.push(PostImageRecord {
                    rel_path: rel.clone(),
                    existed_after: false,
                    post_sha256: None,
                    post_mode: None,
                });
            }
        }

        tx_rec.phase = TxPhase::Committed;
        tx_rec.post_images = post_images;
        write_wal_file(
            &post_path,
            &serialize_post_images(&tx_rec.post_images),
            self.strict_fsync,
        )?;
        fs::rename(&open_path, &committed_path)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }

        if let Some(owner) = owner_session_id {
            self.tx_owners.insert(tx_id.clone(), owner.to_string());
        }
        self.cumulative_snapshot_bytes = self
            .cumulative_snapshot_bytes
            .saturating_add(tx_rec.snapshot_bytes);
        self.ring.push_back(tx_rec);

        Ok(CommitReceipt {
            tx_id,
            snapshot_id,
            snapshot_bytes: snap_handle.total_bytes,
            mutated_count: ops.len(),
        })
    }

    pub(super) fn ensure_ring_capacity(&mut self, incoming_snapshot_bytes: u64) -> Result<(), GateError> {
        while !self.ring.is_empty()
            && (self.ring.len() >= self.policy.max_snapshots
                || self
                    .cumulative_snapshot_bytes
                    .saturating_add(incoming_snapshot_bytes)
                    > self.policy.max_cumulative_snapshot_bytes)
        {
            let Some(evict_pos) = self.ring.iter().position(|r| !r.pinned) else {
                if self.ring.len() >= self.policy.max_snapshots {
                    return Err(GateError::QuotaExceeded(
                        "snapshot ring full and all active snapshots are pinned".into(),
                    ));
                }
                return Err(GateError::NoSpace(format!(
                    "cumulative pinned snapshot bytes {} + incoming {} exceeds cap {}",
                    self.cumulative_snapshot_bytes,
                    incoming_snapshot_bytes,
                    self.policy.max_cumulative_snapshot_bytes
                )));
            };
            if let Some(evicted) = self.ring.remove(evict_pos) {
                let committed_path = self
                    .journal_dir
                    .join(format!("{}.committed", evicted.tx_id));
                let post_path = self.journal_dir.join(format!("{}.post", evicted.tx_id));
                let snap_dir = self.driver.snapshots_root().join(&evicted.snapshot_id);
                let _ = fs::remove_file(&committed_path);
                let _ = fs::remove_file(&post_path);
                if snap_dir.exists() {
                    let _ = fs::remove_dir_all(&snap_dir);
                }
                self.tx_owners.remove(&evicted.tx_id);
                self.cumulative_snapshot_bytes = self
                    .cumulative_snapshot_bytes
                    .saturating_sub(evicted.snapshot_bytes);
            }
        }
        Ok(())
    }

    pub(super) fn record_reverted_tx(&mut self, tx_id: &str) {
        if !self.reverted_history.iter().any(|existing| existing == tx_id) {
            if self.reverted_history.len() >= MAX_REVERTED_HISTORY {
                self.reverted_history.pop_front();
            }
            self.reverted_history.push_back(tx_id.to_owned());
        }
    }

    pub(super) fn write_reverted_json_atomic(&self) -> Result<(), GateError> {
        let mut json = String::from("{\"reverted_tx_ids\":[");
        for (i, id) in self.reverted_history.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push('"');
            json.push_str(id);
            json.push('"');
        }
        json.push_str("]}\n");

        let tmp = self.journal_dir.join("reverted.json.tmp");
        let dst = self.journal_dir.join("reverted.json");
        write_wal_file(&tmp, &json, self.strict_fsync)?;
        fs::rename(&tmp, &dst)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        Ok(())
    }
}
