// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use std::fs;
use std::path::Path;
use std::time::Instant;

use saebyeok_gate::{
    FileMutationOp, QuotaPolicy, SimulatedCrashPoint, TxJournal, DEFAULT_MAX_PINNED_SNAPSHOTS,
    DEFAULT_MAX_SNAPSHOTS,
};

use crate::ipc_ring::{IpcError, IpcRing};
use crate::psi::PsiScheduler;

/// Configuration for the compressed 24/7 OS soak harness (`H5`).
#[derive(Debug, Clone, Copy)]
pub struct SoakConfig {
    pub cycles: usize,
    pub ring_slots: usize,
    pub seed: u64,
    /// Interval (in cycles) between real filesystem `TxJournal` transactions.
    pub fs_wal_interval: usize,
    /// Interval (in WAL transactions) for injecting a simulated crash + rollback recovery.
    pub wal_crash_every: usize,
    /// Interval (in cycles) for injecting a simulated crashed IPC client lease.
    pub client_crash_every: usize,
    /// Enable `strict_fsync` on filesystem WAL checkpoints.
    pub strict_fsync: bool,
}

impl Default for SoakConfig {
    fn default() -> Self {
        Self {
            cycles: 10_000,
            ring_slots: 16,
            seed: 42,
            fs_wal_interval: 50,
            wal_crash_every: 10,
            client_crash_every: 25,
            strict_fsync: false,
        }
    }
}

/// Measured invariants emitted by the 10,000-cycle soak test (`H5`).
#[derive(Debug, Clone)]
pub struct SoakReport {
    pub cycles_completed: usize,
    pub deadlocks: usize,
    pub open_handle_delta: i64,
    pub max_active_snapshots: usize,
    pub max_pinned_snapshots: usize,
    pub tx_committed: usize,
    pub tx_rolled_back: usize,
    pub tx_rollback_failures: usize,
    pub rollback_success_rate: f64,
    pub reclaimed_dead_leases: usize,
    pub busy429_events: usize,
    pub psi_reclaim_events: usize,
    pub elapsed_ms: f64,
}

/// Deterministic XorShift64 PRNG (zero external crates).
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Counts live open file descriptors on Linux (`/proc/self/fd`), or returns `None` on non-Linux.
fn live_process_fd_count() -> Option<i64> {
    #[cfg(target_os = "linux")]
    {
        fs::read_dir("/proc/self/fd")
            .ok()
            .map(|iter| iter.count() as i64)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Executes a continuous multi-subsystem 24/7 OS soak (default `10,000` cycles):
/// - Lock-free epoch-guarded `IpcRing` admission, CRC32C consume, periodic client crash +
///   `Quarantined` grace-epoch reclamation, and `Busy429` backpressure checks.
/// - `PSI` closed-loop tick scheduler under oscillating CPU/memory contention & `< 16 GB` reclaim.
/// - Real `TxJournal` WAL mutate/commit/crash-rollback + bounded snapshot ring rotation (`<= 32`,
///   `<= 8` pinned).
/// - Strict `open_handle_delta == 0` and `deadlocks == 0` accounting.
pub fn run_soak_test(work_root: &Path, cfg: &SoakConfig) -> Result<SoakReport, String> {
    let t0 = Instant::now();
    let sandbox = work_root.join("sandbox");
    let state = work_root.join("state");
    let _ = fs::remove_dir_all(work_root);
    fs::create_dir_all(&sandbox).map_err(|e| e.to_string())?;
    fs::create_dir_all(&state).map_err(|e| e.to_string())?;

    // Seed baseline target files inside sandbox.
    for i in 0..4usize {
        fs::write(
            sandbox.join(format!("slot_{i}.dat")),
            format!("init_seed_{}_{i}\n", cfg.seed),
        )
        .map_err(|e| e.to_string())?;
    }

    let fd_before = live_process_fd_count();
    let mut tracked_open_handles: i64 = 0;

    let mut ring = IpcRing::new(cfg.ring_slots);
    let mut psi = PsiScheduler::new(8, 12, 10);
    let mut journal =
        TxJournal::open(&sandbox, &state, QuotaPolicy::default()).map_err(|e| e.to_string())?;
    journal.set_strict_fsync(cfg.strict_fsync);

    let mut rng = XorShift64::new(cfg.seed ^ 0xDAE4_A105);
    let mut deadlocks = 0usize;
    let mut max_active_snapshots = 0usize;
    let mut max_pinned_snapshots = 0usize;
    let mut tx_committed = 0usize;
    let mut tx_rolled_back = 0usize;
    let mut tx_rollback_failures = 0usize;
    let mut reclaimed_dead_leases = 0usize;
    let mut busy429_events = 0usize;
    let mut psi_reclaim_events = 0usize;

    let mut cpu_total_us = 10_000u64;
    let mut mem_total_us = 2_000u64;
    let mut wal_ops_count = 0usize;
    let mut dead_pid_threshold = 50_000u32;

    for cycle in 0..cfg.cycles {
        let now_ms = (cycle as u64).saturating_mul(10);
        let now_ns = now_ms.saturating_mul(1_000_000);

        // 1. IPC ring cycle: inject crashed client periodically, then reap & admit healthy client.
        if cfg.client_crash_every > 0 && cycle % cfg.client_crash_every == 0 {
            let crash_cid = 900 + ((cycle as u32) % 4);
            let crash_pid = dead_pid_threshold;
            dead_pid_threshold = dead_pid_threshold.saturating_add(1);
            // Attempt filling per-client cap + verify Busy429 backpressure works!
            let cap = ring.max_slots_per_client();
            for _ in 0..=cap {
                match ring.claim_slot(crash_cid, crash_pid, 1, now_ns) {
                    Ok(_) => tracked_open_handles += 1,
                    Err(IpcError::Busy429(_)) => busy429_events += 1,
                    Err(_) => {}
                }
            }
            // Simulate abrupt client crash: 2 reap sweeps transition Claimed -> Quarantined -> Free.
            let r1 = ring.reap_expired_and_dead(now_ns + 300_000_000, |pid, _| pid < 50_000);
            reclaimed_dead_leases += r1.newly_quarantined;
            tracked_open_handles -= r1.newly_quarantined as i64;
            let _r2 = ring.reap_expired_and_dead(now_ns + 310_000_000, |pid, _| pid < 50_000);
        }

        // Healthy client roundtrip.
        let healthy_cid = 1 + ((cycle as u32) % 4);
        let healthy_pid = 1000 + healthy_cid;
        match ring.claim_slot(healthy_cid, healthy_pid, 77, now_ns) {
            Ok(ticket) => {
                tracked_open_handles += 1;
                let msg = format!("cycle={cycle};seed={}", cfg.seed);
                ring.submit_payload(ticket, msg.as_bytes())
                    .map_err(|e| e.to_string())?;
                let consumed = ring
                    .consume_submitted(ticket.slot_idx)
                    .map_err(|e| e.to_string())?;
                tracked_open_handles -= 1;
                if consumed.payload != msg.as_bytes() {
                    return Err("IPC payload mismatch during soak".into());
                }
            }
            Err(IpcError::Busy429(_)) => {
                busy429_events += 1;
                // Reap and retry; if still stuck, record a deadlock!
                let r1 = ring.reap_expired_and_dead(now_ns + 300_000_000, |pid, _| pid < 50_000);
                reclaimed_dead_leases += r1.newly_quarantined;
                tracked_open_handles -= r1.newly_quarantined as i64;
                let _ = ring.reap_expired_and_dead(now_ns + 310_000_000, |pid, _| pid < 50_000);
                if ring.claim_slot(healthy_cid, healthy_pid, 77, now_ns).is_err() {
                    deadlocks += 1;
                } else {
                    // Clean up retry lease via immediate reap on next tick if needed.
                    let r_clean = ring.reap_expired_and_dead(now_ns + 600_000_000, |_, _| false);
                    let _ = ring.reap_expired_and_dead(now_ns + 610_000_000, |_, _| false);
                    reclaimed_dead_leases += r_clean.newly_quarantined;
                }
            }
            Err(e) => return Err(e.to_string()),
        }

        // 2. PSI closed-loop tick (oscillating calm vs burst contention).
        let burst = (cycle % 400) >= 350;
        let jitter = rng.next_u64() % 400;
        if burst {
            cpu_total_us += 2_600 + jitter; // ~26-30% CPU pressure
            mem_total_us += 1_200 + (jitter / 2); // ~12-14% MEM pressure (<16GB triggers reclaim)
        } else {
            cpu_total_us += 100 + (jitter / 4);
            mem_total_us += 50;
        }
        let psi_dec = psi.step_from_total_us(cpu_total_us, mem_total_us, 3072, now_ms);
        if psi_dec.reclaim_slabs {
            psi_reclaim_events += 1;
        }

        // 3. Real filesystem TxJournal WAL transaction + rotation + periodic crash rollback.
        if cfg.fs_wal_interval > 0 && cycle % cfg.fs_wal_interval == 0 {
            wal_ops_count += 1;
            let target_rel = format!("slot_{}.dat", wal_ops_count % 4);
            let target_path = sandbox.join(&target_rel);
            let pre_bytes = fs::read(&target_path).map_err(|e| e.to_string())?;
            let ops = vec![
                FileMutationOp::WriteFile {
                    rel_path: target_rel.clone(),
                    contents: format!("cycle_{cycle}_wal_{wal_ops_count}\n").into_bytes(),
                    mode: Some(0o644),
                },
                FileMutationOp::WriteFile {
                    rel_path: format!("ephemeral_{wal_ops_count}.tmp"),
                    contents: b"temp".to_vec(),
                    mode: Some(0o644),
                },
            ];

            if cfg.wal_crash_every > 0 && wal_ops_count % cfg.wal_crash_every == 0 {
                // Inject simulated crash mid-mutation and immediately recover!
                let _ = journal.execute_transaction_with_fault(
                    &ops,
                    now_ms,
                    Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit),
                );
                let _rep = journal.recover_on_startup().map_err(|e| e.to_string())?;
                let restored_bytes = fs::read(&target_path).map_err(|e| e.to_string())?;
                let tombstone_gone = !sandbox
                    .join(format!("ephemeral_{wal_ops_count}.tmp"))
                    .exists();
                if restored_bytes == pre_bytes && tombstone_gone {
                    tx_rolled_back += 1;
                } else {
                    tx_rollback_failures += 1;
                }
            } else {
                let receipt = journal
                    .execute_transaction(&ops, now_ms)
                    .map_err(|e| e.to_string())?;
                tx_committed += 1;
                // Pin up to max_pinned_snapshots (8) early transactions to stress ring eviction!
                if journal.pinned_snapshot_count() < DEFAULT_MAX_PINNED_SNAPSHOTS
                    && wal_ops_count <= 8
                {
                    let _ = journal.pin_snapshot(&receipt.tx_id);
                }
                // Remove ephemeral file cleanly via next overwrite or leave bounded.
                let _ = fs::remove_file(sandbox.join(format!("ephemeral_{wal_ops_count}.tmp")));
            }

            max_active_snapshots = max_active_snapshots.max(journal.active_snapshot_count());
            max_pinned_snapshots = max_pinned_snapshots.max(journal.pinned_snapshot_count());
            if journal.active_snapshot_count() > DEFAULT_MAX_SNAPSHOTS
                || journal.pinned_snapshot_count() > DEFAULT_MAX_PINNED_SNAPSHOTS
            {
                return Err(format!(
                    "snapshot ring quota breached: active={}, pinned={}",
                    journal.active_snapshot_count(),
                    journal.pinned_snapshot_count()
                ));
            }
        }
    }

    // Drain any residual quarantined slots cleanly.
    let _ = ring.reap_expired_and_dead(u64::MAX / 2, |_, _| true);
    let _ = ring.reap_expired_and_dead(u64::MAX / 2 + 10, |_, _| true);

    let fd_delta = match (fd_before, live_process_fd_count()) {
        (Some(before), Some(after)) => (after - before).max(tracked_open_handles),
        _ => tracked_open_handles,
    };

    let total_rb = tx_rolled_back + tx_rollback_failures;
    let rollback_success_rate = if total_rb == 0 {
        1.0
    } else {
        tx_rolled_back as f64 / total_rb as f64
    };

    Ok(SoakReport {
        cycles_completed: cfg.cycles,
        deadlocks,
        open_handle_delta: fd_delta,
        max_active_snapshots,
        max_pinned_snapshots,
        tx_committed,
        tx_rolled_back,
        tx_rollback_failures,
        rollback_success_rate,
        reclaimed_dead_leases,
        busy429_events,
        psi_reclaim_events,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
