// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Startup WAL recovery (`.open` descending order, `.corrupt` quarantine), surgical
//! single-transaction `.open` rollback (`recover_one`), and fail-closed `undo_committed`.

use std::fs;
use std::time::Instant;

use crate::confinement::{strip_suid_sgid, sync_dir, FileSecurityInfo};
use crate::crypto::sha256;
use crate::error::GateError;
use crate::storage::{RestoreReport, RollbackStorage, SnapshotHandle, StorageDriverKind};

use super::codec::{
    deserialize_post_images, deserialize_tx_record, load_reverted_history, parse_path_order,
    parse_tx_filename_order, parse_tx_id_order, quarantine_corrupt_wal,
};
use super::{RecoveryReport, TxJournal, TxPhase};

impl TxJournal {
    /// Startup / `saebyeokd`-disconnect crash recovery (`< 1 s` SLO):
    /// 1. Reloads persisted `reverted.json` and advances `tx_counter` past all persisted WAL files.
    /// 2. Removes orphaned `.prep` staging files and unused snapshot dirs.
    /// 3. Reverts `.open` transactions in DESCENDING `(created_mono_ms, counter)` order;
    ///    quarantines corrupt `.open` files as `.open.corrupt` instead of bricking daemon startup.
    /// 4. Reloads `.committed` records (including `PINNED=1`, `OWNER_SESSION`, and `.post` sidecars).
    pub fn recover_on_startup(&mut self) -> Result<RecoveryReport, GateError> {
        let t0 = Instant::now();
        let mut cleaned_prep = 0usize;
        let mut reverted_open = 0usize;
        let mut restored_existed = 0usize;
        let mut unlinked_created = 0usize;
        let mut loaded_committed = 0usize;

        self.ring.clear();
        self.tx_owners.clear();
        self.cumulative_snapshot_bytes = 0;

        for prev_id in load_reverted_history(&self.journal_dir.join("reverted.json")) {
            if let Some((_, ctr)) = parse_tx_id_order(&prev_id) {
                self.tx_counter = self.tx_counter.max(ctr);
            }
            self.record_reverted_tx(&prev_id);
        }

        let mut prep_files = Vec::new();
        let mut open_files = Vec::new();
        let mut committed_files = Vec::new();

        for entry in fs::read_dir(&self.journal_dir)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if let Some((_, ctr)) = parse_tx_filename_order(name) {
                    self.tx_counter = self.tx_counter.max(ctr);
                }
                if name.ends_with(".prep") {
                    prep_files.push(path);
                } else if name.ends_with(".open") {
                    open_files.push(path);
                } else if name.ends_with(".committed") {
                    committed_files.push(path);
                }
            }
        }

        prep_files.sort();
        open_files.sort_by(|a, b| {
            let ka = parse_path_order(a);
            let kb = parse_path_order(b);
            kb.cmp(&ka).then_with(|| b.cmp(a))
        });
        committed_files.sort_by(|a, b| {
            let ka = parse_path_order(a);
            let kb = parse_path_order(b);
            ka.cmp(&kb).then_with(|| a.cmp(b))
        });

        for p in prep_files {
            if let Ok(content) = fs::read_to_string(&p) {
                if let Ok((rec, _)) = deserialize_tx_record(&content, TxPhase::Prep) {
                    let snap_dir = self.driver.snapshots_root().join(&rec.snapshot_id);
                    if snap_dir.exists() {
                        let _ = fs::remove_dir_all(&snap_dir);
                    }
                }
            }
            let _ = fs::remove_file(&p);
            cleaned_prep += 1;
        }

        for p in open_files {
            let Ok(content) = fs::read_to_string(&p) else {
                quarantine_corrupt_wal(&p);
                continue;
            };
            let Ok((rec, _)) = deserialize_tx_record(&content, TxPhase::Open) else {
                quarantine_corrupt_wal(&p);
                continue;
            };
            if let Some((_, ctr)) = parse_tx_id_order(&rec.tx_id) {
                self.tx_counter = self.tx_counter.max(ctr);
            }
            let handle = SnapshotHandle {
                snapshot_id: rec.snapshot_id.clone(),
                tx_id: rec.tx_id.clone(),
                driver: StorageDriverKind::AtomicCowDir,
                storage_dir: self.driver.snapshots_root().join(&rec.snapshot_id),
                entries: rec.entries.clone(),
                total_bytes: rec.snapshot_bytes,
            };

            let Ok(rep) = self.driver.restore_snapshot(&handle, self.strict_fsync) else {
                quarantine_corrupt_wal(&p);
                continue;
            };
            restored_existed += rep.restored_existed;
            unlinked_created += rep.unlinked_created;
            reverted_open += 1;

            self.record_reverted_tx(&rec.tx_id);
            self.write_reverted_json_atomic()?;

            let _ = fs::remove_file(&p);
            let _ = fs::remove_file(self.journal_dir.join(format!("{}.post", rec.tx_id)));
            let _ = self.driver.delete_snapshot(&handle);
        }

        for p in committed_files {
            let Ok(content) = fs::read_to_string(&p) else {
                continue;
            };
            if let Ok((mut rec, owner_opt)) = deserialize_tx_record(&content, TxPhase::Committed) {
                if let Some((_, ctr)) = parse_tx_id_order(&rec.tx_id) {
                    self.tx_counter = self.tx_counter.max(ctr);
                }
                let post_path = self.journal_dir.join(format!("{}.post", rec.tx_id));
                if let Ok(post_text) = fs::read_to_string(&post_path) {
                    if let Ok(posts) = deserialize_post_images(&post_text) {
                        rec.post_images = posts;
                    }
                }
                if let Some(owner) = owner_opt {
                    self.tx_owners.insert(rec.tx_id.clone(), owner);
                }
                self.cumulative_snapshot_bytes = self
                    .cumulative_snapshot_bytes
                    .saturating_add(rec.snapshot_bytes);
                self.ring.push_back(rec);
                loaded_committed += 1;
            }
        }

        if self.strict_fsync && (cleaned_prep > 0 || reverted_open > 0) {
            sync_dir(&self.journal_dir)?;
        }
        self.journal_faulted = false;

        Ok(RecoveryReport {
            cleaned_prep,
            reverted_open,
            restored_existed,
            unlinked_created,
            loaded_committed,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Surgically reverts a single `.open` WAL transaction `tx_id` without touching unrelated
    /// active/committed transactions (`recover_one`).
    pub fn recover_one(&mut self, tx_id: &str) -> Result<RestoreReport, GateError> {
        if !crate::storage::is_safe_backup_basename(tx_id) {
            return Err(GateError::ConfinementViolation(format!(
                "unsafe tx_id '{tx_id}'"
            )));
        }
        let open_path = self.journal_dir.join(format!("{tx_id}.open"));
        let content = fs::read_to_string(&open_path).map_err(|e| {
            GateError::JournalError(format!("missing or unreadable open WAL '{tx_id}.open': {e}"))
        })?;
        let (rec, _) = match deserialize_tx_record(&content, TxPhase::Open) {
            Ok(v) => v,
            Err(err) => {
                quarantine_corrupt_wal(&open_path);
                return Err(err);
            }
        };
        let handle = SnapshotHandle {
            snapshot_id: rec.snapshot_id.clone(),
            tx_id: rec.tx_id.clone(),
            driver: StorageDriverKind::AtomicCowDir,
            storage_dir: self.driver.snapshots_root().join(&rec.snapshot_id),
            entries: rec.entries.clone(),
            total_bytes: rec.snapshot_bytes,
        };
        let rep = self.driver.restore_snapshot(&handle, self.strict_fsync)?;
        self.record_reverted_tx(&rec.tx_id);
        self.write_reverted_json_atomic()?;

        let _ = fs::remove_file(&open_path);
        let _ = fs::remove_file(self.journal_dir.join(format!("{}.post", rec.tx_id)));
        let _ = self.driver.delete_snapshot(&handle);
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        Ok(rep)
    }

    /// Explicit operator undo strictly verifying BOTH `(tx_id, snapshot_id)` AND that every
    /// live target file still matches `post_sha256` & `post_mode` (failing closed when `.post`
    /// is missing, truncated, or corrupted!).
    pub fn undo_committed(
        &mut self,
        tx_id: &str,
        snapshot_id: &str,
    ) -> Result<RestoreReport, GateError> {
        let pos = self
            .ring
            .iter()
            .position(|r| r.tx_id == tx_id && r.snapshot_id == snapshot_id)
            .ok_or_else(|| {
                GateError::JournalError(format!(
                    "undo rejected: no committed tx matching (tx_id='{tx_id}', snapshot_id='{snapshot_id}')"
                ))
            })?;

        let rec = self.ring[pos].clone();

        if rec.post_images.len() != rec.entries.len() {
            return Err(GateError::JournalError(format!(
                "undo refused: missing or corrupt post-image sidecar for tx '{tx_id}' (entries={}, post_images={})",
                rec.entries.len(),
                rec.post_images.len()
            )));
        }

        for post in &rec.post_images {
            let confined = self.driver.sandbox().confine_relative(&post.rel_path, true)?;
            if post.existed_after {
                if !confined.exists() {
                    return Err(GateError::PostTxModified(format!(
                        "undo refused: '{}' was deleted after tx '{}'",
                        post.rel_path, tx_id
                    )));
                }
                let meta = fs::symlink_metadata(&confined)?;
                let sec = FileSecurityInfo::from_metadata(&meta);
                let live_mode = strip_suid_sgid(sec.mode) & 0o777;
                let live_hash = sha256(&fs::read(&confined)?);

                if post.post_sha256 != Some(live_hash) {
                    return Err(GateError::PostTxModified(format!(
                        "undo refused: '{}' live SHA-256 differs from post_sha256 (post-tx user edit detected)",
                        post.rel_path
                    )));
                }
                if let Some(expected_mode) = post.post_mode {
                    if live_mode != (expected_mode & 0o777) {
                        return Err(GateError::PostTxModified(format!(
                            "undo refused: '{}' live mode {:o} differs from post_mode {:o}",
                            post.rel_path, live_mode, expected_mode
                        )));
                    }
                }
            } else if confined.exists() {
                return Err(GateError::PostTxModified(format!(
                    "undo refused: '{}' was recreated after tx '{}'",
                    post.rel_path, tx_id
                )));
            }
        }

        let handle = SnapshotHandle {
            snapshot_id: rec.snapshot_id.clone(),
            tx_id: rec.tx_id.clone(),
            driver: StorageDriverKind::AtomicCowDir,
            storage_dir: self.driver.snapshots_root().join(&rec.snapshot_id),
            entries: rec.entries.clone(),
            total_bytes: rec.snapshot_bytes,
        };

        let report = self.driver.restore_snapshot(&handle, self.strict_fsync)?;

        self.record_reverted_tx(&rec.tx_id);
        self.write_reverted_json_atomic()?;

        let committed_path = self.journal_dir.join(format!("{}.committed", rec.tx_id));
        let post_path = self.journal_dir.join(format!("{}.post", rec.tx_id));
        let _ = fs::remove_file(&committed_path);
        let _ = fs::remove_file(&post_path);
        let _ = self.driver.delete_snapshot(&handle);
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }

        self.tx_owners.remove(tx_id);
        if let Some(removed) = self.ring.remove(pos) {
            self.cumulative_snapshot_bytes = self
                .cumulative_snapshot_bytes
                .saturating_sub(removed.snapshot_bytes);
        }

        Ok(report)
    }
}
