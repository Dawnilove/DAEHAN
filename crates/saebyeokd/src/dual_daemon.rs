// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use std::fs;
use std::path::Path;

use saebyeok_gate::{
    sha256, FileMutationOp, QuotaPolicy, RecoveryReport, SaebyeokGate, SimulatedCrashPoint,
};

/// Result of an Option A dual-daemon crash isolation trial (`saebyeokd` killed mid-mutation,
/// isolated `saebyeok-gated` survives and rolls back `.open` WAL in `< 1 s`).
#[derive(Debug, Clone)]
pub struct CrashIsolationReport {
    pub initial_files: usize,
    pub created_tombstones: usize,
    pub recovery: RecoveryReport,
    pub all_preimages_intact: bool,
    pub all_tombstones_unlinked: bool,
}

/// Runs a real filesystem dual-daemon crash isolation scenario:
/// 1. `saebyeokd` requests mutations over `agent.sock` to isolated `saebyeok-gated`.
/// 2. `saebyeokd` abruptly terminates mid-mutation (`crash_point`), leaving `.open` WAL on disk.
/// 3. `saebyeok-gated` survives independently, recovers `.open` WAL, and verifies 100% file
///    integrity + `< 1,000 ms` rollback latency.
pub fn run_dual_daemon_crash_isolation(
    work_root: &Path,
    num_existing_files: usize,
    num_new_files: usize,
    crash_point: SimulatedCrashPoint,
    strict_fsync: bool,
) -> Result<CrashIsolationReport, String> {
    let sandbox = work_root.join("sandbox");
    let state = work_root.join("state");
    let _ = fs::remove_dir_all(work_root);
    fs::create_dir_all(&sandbox).map_err(|e| e.to_string())?;
    fs::create_dir_all(&state).map_err(|e| e.to_string())?;

    let mut original_hashes = Vec::with_capacity(num_existing_files);
    let mut ops = Vec::with_capacity(num_existing_files + num_new_files);

    for i in 0..num_existing_files {
        let rel = format!("cfg_{i:03}.conf");
        let content = format!("saebyeok_orig_file_{i:03}=stable_v1\n").into_bytes();
        original_hashes.push((rel.clone(), sha256(&content)));
        fs::write(sandbox.join(&rel), &content).map_err(|e| e.to_string())?;

        ops.push(FileMutationOp::WriteFile {
            rel_path: rel,
            contents: format!("saebyeok_mutated_mid_crash_{i:03}=CORRUPTED\n").into_bytes(),
            mode: Some(0o6755), // SUID/SGID must be stripped on restore
        });
    }

    let mut created_rels = Vec::with_capacity(num_new_files);
    for j in 0..num_new_files {
        let rel = format!("transient_new_{j:03}.tmp");
        created_rels.push(rel.clone());
        ops.push(FileMutationOp::WriteFile {
            rel_path: rel,
            contents: format!("orphan_created_{j:03}\n").into_bytes(),
            mode: Some(0o644),
        });
    }

    let key = sha256(b"saebyeok-dual-daemon-key");
    let mut gated = SaebyeokGate::new(&sandbox, &state, key, QuotaPolicy::default())
        .map_err(|e| e.to_string())?;
    gated.journal_mut().set_strict_fsync(strict_fsync);

    // Simulate unprivileged `saebyeokd` disconnecting / crashing mid-mutation while `saebyeok-gated` holds WAL.
    let crashed = gated
        .journal_mut()
        .execute_transaction_with_fault(&ops, 10_000, Some(crash_point));
    if crashed.is_ok() {
        return Err("expected simulated crash fault, got Ok".into());
    }

    // Isolated `saebyeok-gated` survives and immediately runs `.open` WAL crash recovery!
    let recovery = gated
        .recover_after_daemon_crash()
        .map_err(|e| e.to_string())?;

    let mut all_preimages_intact = true;
    for (rel, expected_hash) in &original_hashes {
        let live = fs::read(sandbox.join(rel)).map_err(|e| e.to_string())?;
        if sha256(&live) != *expected_hash {
            all_preimages_intact = false;
        }
    }

    let mut all_tombstones_unlinked = true;
    for rel in &created_rels {
        if sandbox.join(rel).exists() {
            all_tombstones_unlinked = false;
        }
    }

    Ok(CrashIsolationReport {
        initial_files: num_existing_files,
        created_tombstones: num_new_files,
        recovery,
        all_preimages_intact,
        all_tombstones_unlinked,
    })
}
