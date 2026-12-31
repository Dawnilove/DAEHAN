// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Bounded ephemeral virtual-session child-process registry (`GATE-17` zombie reaper +
//! Linux `/proc` descendant tree termination) and `< 240 ms` metacognitive rollback types.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_contract::FailureEpisodeRecord;
use saebyeok_core::MetacognitiveRollbackDecision;

const VIRTUAL_PROC_REAP_DEADLINE: Duration = Duration::from_millis(150);

/// Summary of terminated & reaped ephemeral virtual-session child processes for a transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcessReapReport {
    pub terminated_real_children: usize,
    pub terminated_simulated_pids: usize,
}

impl ProcessReapReport {
    #[must_use]
    pub const fn total_terminated(&self) -> usize {
        self.terminated_real_children + self.terminated_simulated_pids
    }
}

/// Safe (`#![forbid(unsafe_code)]`) registry managing ephemeral virtual-session child processes
/// associated with `TxJournal` transactions. Guarantees RAII cleanup on `Drop`.
#[derive(Debug, Default)]
pub struct VirtualProcessRegistry {
    real_children: HashMap<String, Vec<Child>>,
    simulated_pids: HashMap<String, Vec<u32>>,
}

impl VirtualProcessRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a live `std::process::Child` handle owned by transaction `tx_id`.
    pub fn register_child(&mut self, tx_id: impl Into<String>, child: Child) {
        self.real_children
            .entry(tx_id.into())
            .or_default()
            .push(child);
    }

    /// Registers a simulated virtual-session child PID for headless deterministic testing.
    pub fn register_simulated_pid(&mut self, tx_id: impl Into<String>, pid: u32) {
        self.simulated_pids
            .entry(tx_id.into())
            .or_default()
            .push(pid);
    }

    #[must_use]
    pub fn active_count_for_tx(&self, tx_id: &str) -> usize {
        let real = self.real_children.get(tx_id).map_or(0, Vec::len);
        let sim = self.simulated_pids.get(tx_id).map_or(0, Vec::len);
        real + sim
    }

    #[must_use]
    pub fn total_active_count(&self) -> usize {
        let real: usize = self.real_children.values().map(Vec::len).sum();
        let sim: usize = self.simulated_pids.values().map(Vec::len).sum();
        real + sim
    }

    /// Reaps any already-exited child processes across all transactions (`GATE-17`).
    pub fn reap_exited(&mut self) -> usize {
        let mut reaped = 0usize;
        self.real_children.retain(|_, children| {
            children.retain_mut(|child| match child.try_wait() {
                Ok(Some(_)) => {
                    reaped += 1;
                    false
                }
                _ => true,
            });
            !children.is_empty()
        });
        reaped
    }

    /// Immediately kills and reaps every registered virtual child process (and Linux descendants)
    /// for `tx_id` within `<= 150 ms` so rollback SLA (`< 240 ms`) is preserved (`GATE-17`).
    pub fn terminate_and_reap_tx(&mut self, tx_id: &str) -> ProcessReapReport {
        let mut report = ProcessReapReport::default();

        if let Some(children) = self.real_children.remove(tx_id) {
            let deadline = Instant::now() + VIRTUAL_PROC_REAP_DEADLINE;
            for mut child in children {
                let already_exited = matches!(child.try_wait(), Ok(Some(_)));
                if !already_exited {
                    kill_linux_descendants(child.id());
                    let _ = child.kill();
                    loop {
                        match child.try_wait() {
                            Ok(Some(_)) | Err(_) => break,
                            Ok(None) => {
                                if Instant::now() >= deadline {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(2));
                            }
                        }
                    }
                }
                report.terminated_real_children += 1;
            }
        }

        if let Some(pids) = self.simulated_pids.remove(tx_id) {
            report.terminated_simulated_pids += pids.len();
        }

        report
    }

    /// Terminates and reaps all remaining registered child processes across all transactions.
    pub fn terminate_all(&mut self) -> ProcessReapReport {
        let tx_ids: Vec<String> = self
            .real_children
            .keys()
            .chain(self.simulated_pids.keys())
            .cloned()
            .collect();
        let mut total = ProcessReapReport::default();
        for tx_id in tx_ids {
            let r = self.terminate_and_reap_tx(&tx_id);
            total.terminated_real_children += r.terminated_real_children;
            total.terminated_simulated_pids += r.terminated_simulated_pids;
        }
        total
    }
}

impl Drop for VirtualProcessRegistry {
    fn drop(&mut self) {
        let _ = self.terminate_all();
    }
}

pub(crate) fn kill_linux_descendants(root_pid: u32) {
    let kill_bin = if Path::new("/usr/bin/kill").is_file() {
        Path::new("/usr/bin/kill")
    } else if Path::new("/bin/kill").is_file() {
        Path::new("/bin/kill")
    } else {
        return;
    };
    let mut visited = HashSet::new();
    let mut queue = vec![root_pid];
    let mut descendants = Vec::new();
    visited.insert(root_pid);
    while let Some(pid) = queue.pop() {
        if descendants.len() >= 256 {
            break;
        }
        let task_dir = format!("/proc/{pid}/task");
        let Ok(entries) = fs::read_dir(&task_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let children_path = entry.path().join("children");
            let Ok(raw) = fs::read_to_string(&children_path) else {
                continue;
            };
            for tok in raw.split_whitespace() {
                if let Ok(cpid) = tok.parse::<u32>() {
                    if cpid > 1 && visited.insert(cpid) {
                        descendants.push(cpid);
                        queue.push(cpid);
                    }
                }
            }
        }
    }
    for dpid in descendants.into_iter().rev() {
        let _ = Command::new(kill_bin)
            .args(["-9", &dpid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Post-action outcome telemetry fed to `SaebyeokGate::evaluate_and_rollback_action`.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionOutcomeTelemetry {
    pub session_id: String,
    pub tx_id: String,
    pub snapshot_id: String,
    pub exit_code: i32,
    pub visual_prediction_err: f64,
    pub tau_vis_err: f64,
    pub logit_norm_entropy: f64,
    pub hippocampus_grounded_sim: f64,
    pub estimated_wal_restore_ms: f64,
    pub model_num_layers: u32,
    pub cluster_tag: u32,
    pub hidden_post_norm: Vec<f32>,
    pub correction_dir: Vec<f32>,
}

/// Result of metacognitive `< 240 ms` atomic process+WAL rollback & `Layer 39` episode emission.
#[derive(Debug, Clone, PartialEq)]
pub struct MetacognitiveRollbackReport {
    pub decision: MetacognitiveRollbackDecision,
    pub rolled_back: bool,
    pub terminated_processes: usize,
    pub restored_existed: usize,
    pub unlinked_created: usize,
    pub preimage_sha256_verified: usize,
    pub orphan_tombstones: usize,
    pub rollback_elapsed_ms: f64,
    pub within_240ms_sla: bool,
    pub failure_episode: Option<FailureEpisodeRecord>,
}
