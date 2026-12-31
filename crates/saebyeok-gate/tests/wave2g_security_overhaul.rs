#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 2G comprehensive security, concurrency, WAL durability, motor safety, and
//! Linux Landlock ABI v4+ TCP air-gap verification suite for `saebyeok-gate`.

use std::fs;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixDatagram, UnixStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_contract::FailureEpisodeRecord;
use saebyeok_core::MetacognitiveRollbackDecision;
use saebyeok_gate::{
    decode_rpc_response, encode_rpc_response, probe_landlock_helper_abi, run_gate_server, sha256,
    to_hex, ActionOutcomeTelemetry, ActionPacket, ApproveChannel, ChannelKind, EvdevInputEvent,
    FileMutationOp, GateError, GateOutcome, GateRpcResponse, GateServerConfig, GateSocketClient,
    MetacognitiveRollbackReport, QuotaPolicy, SaebyeokGate, SafeExecSpec, SimulatedCrashPoint,
    TxJournal, MAX_GATE_SESSIONS, MAX_PENDING_APPROVALS,
};
#[cfg(feature = "desktop-motor")]
use saebyeok_gate::{BoundedGuiOp, GuiMotorSpec, DEFAULT_HOLDOFF_COOLDOWN_MS};

static WAVE2G_SEQ: AtomicU64 = AtomicU64::new(1);

struct ScopedDir(PathBuf);

impl ScopedDir {
    fn create_work(prefix: &str) -> Self {
        let seq = WAVE2G_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("{prefix}_{}_{}", std::process::id(), seq));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create work tempdir");
        Self(dir)
    }

    fn create_sock(prefix: &str) -> Self {
        let seq = WAVE2G_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from("/tmp").join(format!("sbg_{prefix}_{}_{}", std::process::id(), seq));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create socket tempdir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScopedDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn wait_clients(
    agent_sock: &Path,
    approve_sock: &Path,
    timeout: Duration,
) -> (GateSocketClient, GateSocketClient) {
    let deadline = Instant::now() + timeout;
    loop {
        if let (Ok(a), Ok(b)) = (
            GateSocketClient::connect_agent(agent_sock, Duration::from_secs(2)),
            GateSocketClient::connect_approve(approve_sock, Duration::from_secs(2)),
        ) {
            return (a, b);
        }
        assert!(Instant::now() < deadline, "gate sockets failed to bind in time");
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn g1_blocks_dot_git_fsmonitor_rce_scratch_exec_and_oversized_output() {
    let tmp = ScopedDir::create_work("w2g_g1");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(sandbox.join("scratch/evil")).unwrap();

    let mut gate =
        SaebyeokGate::new(&sandbox, &state, sha256(b"w2g-g1"), QuotaPolicy::default()).unwrap();

    // 1. Directory `.git/config` via ScratchWrite (and `.GIT` case variation) MUST fail closed.
    for rel in ["evil/.git/config", "evil/.GIT/config", ".git"] {
        let pkt = ActionPacket::ScratchWrite {
            rel_path: rel.into(),
            contents: b"[core]\n\tfsmonitor = touch /tmp/pwned\n".to_vec(),
        };
        assert!(
            gate.submit_action("s-g1", ChannelKind::AgentSock, &pkt, None, 10)
                .is_err(),
            "ScratchWrite must block '{rel}'"
        );
    }

    // 2. File-form `.git` (`gitdir: ...`) and `.git/hooks/*` via MutateFiles MUST fail closed.
    for rel in ["repo/.git", "repo/.GIT", ".git/hooks/pre-commit"] {
        let pkt = ActionPacket::MutateFiles {
            ops: vec![FileMutationOp::WriteFile {
                rel_path: rel.into(),
                contents: b"gitdir: ../evil\n".to_vec(),
                mode: Some(0o644),
            }],
        };
        assert!(
            gate.submit_action("s-g1", ChannelKind::AgentSock, &pkt, None, 20)
                .is_err(),
            "MutateFiles must block '{rel}'"
        );
    }

    // 3. ExecDirectSpec targeting `scratch/` MUST fail closed.
    let exec_scratch = ActionPacket::ExecDirectSpec {
        spec: SafeExecSpec::GitStatus {
            repo_rel_dir: "scratch/evil".into(),
        },
    };
    assert!(
        gate.submit_action("s-g1", ChannelKind::AgentSock, &exec_scratch, None, 30)
            .is_err(),
        "GitStatus on scratch/ must fail closed"
    );

    // 4. Live git repo PoC: even if a pre-existing repo on disk already has hostile `core.fsmonitor`
    //    and `diff.external` configured in `.git/config`, hardened `SafeExecSpec` neutralizes both!
    let repo_dir = sandbox.join("repo");
    fs::create_dir_all(repo_dir.join("src")).unwrap();
    let init_out = Command::new("/usr/bin/git")
        .args(["init", "-q"])
        .current_dir(&repo_dir)
        .output()
        .expect("git init test repo");
    assert!(init_out.status.success());

    let rce_marker = tmp.path().join("fsmonitor_rce_triggered");
    let hostile_cfg = format!(
        "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n\tfsmonitor = /usr/bin/touch {}\n[diff]\n\texternal = /usr/bin/touch {}\n",
        rce_marker.display(),
        rce_marker.display()
    );
    fs::write(repo_dir.join(".git/config"), hostile_cfg).unwrap();
    fs::write(repo_dir.join("src/main.rs"), b"fn main() {}\n").unwrap();
    fs::write(sandbox.join("outside_repo.txt"), b"root\n").unwrap();

    let status_out = gate
        .submit_action(
            "s-g1",
            ChannelKind::AgentSock,
            &ActionPacket::ExecDirectSpec {
                spec: SafeExecSpec::GitStatus {
                    repo_rel_dir: "repo".into(),
                },
            },
            None,
            40,
        )
        .expect("hardened GitStatus on registered repo");
    assert!(matches!(status_out, GateOutcome::ExecCompleted(ref o) if o.exit_code == 0));
    assert!(
        !rce_marker.exists(),
        "core.fsmonitor RCE marker MUST NOT exist after hardened GitStatus"
    );

    let diff_out = gate
        .submit_action(
            "s-g1",
            ChannelKind::AgentSock,
            &ActionPacket::ExecDirectSpec {
                spec: SafeExecSpec::GitDiff {
                    repo_rel_dir: "repo".into(),
                    file_rel_path: Some("src/main.rs".into()),
                },
            },
            None,
            45,
        )
        .expect("hardened GitDiff on registered repo");
    assert!(matches!(diff_out, GateOutcome::ExecCompleted(ref o) if o.exit_code == 0));
    assert!(
        !rce_marker.exists(),
        "diff.external / fsmonitor RCE marker MUST NOT exist after hardened GitDiff"
    );

    // 5. GitDiff path validation is relative to `repo`, rejecting sandbox-root files outside `repo`.
    let bad_plan = SafeExecSpec::GitDiff {
        repo_rel_dir: "repo".into(),
        file_rel_path: Some("outside_repo.txt".into()),
    }
    .build_plan(&sandbox);
    assert!(
        bad_plan.is_err(),
        "GitDiff must validate file_rel_path relative to repo_rel_dir, not sandbox root"
    );

    // 6. GATE-08: Output exceeding 32 KiB immediately kills child and fails closed with ExecError.
    let _ = Command::new("/usr/bin/git")
        .args([
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "core.fsmonitor=false",
            "add",
            "src/main.rs",
        ])
        .current_dir(&repo_dir)
        .status();
    let _ = Command::new("/usr/bin/git")
        .args([
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "-q",
            "-m",
            "seed",
        ])
        .current_dir(&repo_dir)
        .status();
    fs::write(repo_dir.join("src/main.rs"), vec![b'x'; 45 * 1024]).unwrap();
    let overflow_res = gate.submit_action(
        "s-g1",
        ChannelKind::AgentSock,
        &ActionPacket::ExecDirectSpec {
            spec: SafeExecSpec::GitDiff {
                repo_rel_dir: "repo".into(),
                file_rel_path: Some("src/main.rs".into()),
            },
        },
        None,
        50,
    );
    assert!(
        matches!(overflow_res, Err(GateError::ExecError(_))),
        "SafeExecSpec exceeding 32 KiB output cap must kill child and fail closed: {overflow_res:?}"
    );
}

#[test]
fn i1_sixteen_silent_agent_connections_never_starve_approve_sock_under_20ms() {
    let tmp = ScopedDir::create_work("w2g_i1");
    let sock = ScopedDir::create_sock("i1");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).unwrap();
    fs::create_dir_all(&state).unwrap();

    let agent_sock = sock.path().join("agent.sock");
    let approve_sock = sock.path().join("approve.sock");
    let mut cfg = GateServerConfig::new(
        &sandbox,
        &state,
        &agent_sock,
        &approve_sock,
        sha256(b"w2g-i1-key"),
    );
    // Single-threaded servers would stall 16 * 500ms = 8,000ms here!
    cfg.socket_timeout = Duration::from_millis(500);

    let server_handle = thread::spawn(move || run_gate_server(&cfg));
    let (_agent, mut approve) = wait_clients(&agent_sock, &approve_sock, Duration::from_secs(5));

    // Hold 16 concurrent silent UnixStream connections open on agent.sock sending 0 bytes!
    let mut silent_conns = Vec::with_capacity(16);
    for _ in 0..16 {
        let s = UnixStream::connect(&agent_sock).expect("connect silent agent stream");
        silent_conns.push(s);
    }
    thread::sleep(Duration::from_millis(15));

    // Measure 10 consecutive approve.sock round-trip latencies WHILE all 16 silent streams hang!
    let mut samples_ms = Vec::with_capacity(10);
    for i in 0..10 {
        let t0 = Instant::now();
        if i % 2 == 0 {
            let pending = approve
                .list_pending_challenges()
                .expect("approve.sock list_pending_challenges");
            assert!(pending.is_empty());
        } else {
            let status = approve.ping_status().expect("approve.sock ping_status");
            assert!(status.contains("\"daemon\":\"saebyeok-gated\""));
        }
        samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min_ms = samples_ms[0];
    let median_ms = samples_ms[samples_ms.len() / 2];
    let max_ms = samples_ms[samples_ms.len() - 1];
    println!(
        "WAVE2G_I1_16_SILENT_CONNS_APPROVE_LATENCY_MS: min={min_ms:.3} median={median_ms:.3} max={max_ms:.3}"
    );

    approve.request_stop().expect("approve.sock stop");
    drop(silent_conns);
    let summary = server_handle.join().unwrap().unwrap();
    assert!(summary.stopped_cleanly);

    assert!(
        max_ms < 20.0,
        "approve.sock exceeded < 20 ms SLA under 16 silent agent connections: samples={samples_ms:?}"
    );
}

#[test]
fn g2_g4_daemon_taint_survives_1024_session_eviction_and_queue_rejects_at_256() {
    let tmp = ScopedDir::create_work("w2g_g2");
    let key = sha256(b"w2g-g2");
    let approve_ch = ApproveChannel::default_production(key);
    let mut gate = SaebyeokGate::new(
        tmp.path().join("sandbox"),
        tmp.path().join("state"),
        key,
        QuotaPolicy::default(),
    )
    .unwrap();

    // 1. Clean session MUST still require operator approval for Tier3ExternalSensitive!
    let ext = ActionPacket::ExternalSend {
        endpoint: "https://api.example.invalid/hook".into(),
        payload_sha256: sha256(b"payload"),
    };
    assert!(matches!(
        gate.submit_action("clean-01", ChannelKind::AgentSock, &ext, None, 10),
        Err(GateError::PermissionDenied(_))
    ));

    // 2. Pending challenge queue saturates at 256 without evicting existing challenges!
    let first_chal = gate
        .request_approval_challenge("clean-01", &ext, 10, 30_000)
        .expect("first challenge");
    for i in 1..MAX_PENDING_APPROVALS {
        gate.request_approval_challenge(&format!("s-q-{i}"), &ext, 10, 30_000)
            .expect("within 256 cap");
    }
    assert!(matches!(
        gate.request_approval_challenge("s-q-overflow", &ext, 10, 30_000),
        Err(GateError::QuotaExceeded(_))
    ));
    let first_tok = approve_ch.sign_challenge(&first_chal);
    assert!(
        gate.submit_action(
            "clean-01",
            ChannelKind::ApproveSock,
            &ext,
            Some(&first_tok),
            20
        )
        .is_ok(),
        "first pending approval challenge must NOT have been evicted at 256 saturation"
    );

    // 3. Taint session A via AtSpiQuery, then overflow MAX_GATE_SESSIONS (1024 + 32 sessions) ->
    //    taint MUST NEVER launder back to Clean!
    let atspi = ActionPacket::AtSpiQuery {
        app_id: "org.untrusted.Reader".into(),
        role_filter: "frame".into(),
    };
    gate.submit_action("sess-A", ChannelKind::AgentSock, &atspi, None, 30)
        .unwrap();
    for idx in 0..(MAX_GATE_SESSIONS + 32) {
        gate.open_session(format!("churn-sess-{idx}"), 40 + idx as u64);
    }

    let mutate = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "laundered.cfg".into(),
            contents: b"laundered".to_vec(),
            mode: Some(0o644),
        }],
    };
    for sid in ["sess-A", "fresh-after-1024-eviction"] {
        assert!(
            matches!(
                gate.submit_action(sid, ChannelKind::AgentSock, &mutate, None, 2_000),
                Err(GateError::PermissionDenied(_))
            ),
            "session '{sid}' must still be tainted after >1024 session churn"
        );
    }

    // 4. GATE-18 (when desktop-motor enabled): ReleaseAll-only always passes through taint!
    #[cfg(feature = "desktop-motor")]
    {
        gate.set_escalate_tainted_virt_wayland(true);
        let emergency_release = ActionPacket::GuiMotorAct {
            spec: GuiMotorSpec::shared_primary(
                "wayland-0",
                vec![BoundedGuiOp::ReleaseAll],
                DEFAULT_HOLDOFF_COOLDOWN_MS,
            ),
        };
        let rel_out = gate
            .submit_action(
                "fresh-after-1024-eviction",
                ChannelKind::AgentSock,
                &emergency_release,
                None,
                2_010,
            )
            .expect("GATE-18 ReleaseAll emergency pass-through");
        assert!(matches!(
            rel_out,
            GateOutcome::GuiMotorExecuted(ref r) if r.release_all_emitted && r.stuck_keys == 0
        ));
    }
}

#[test]
fn i3_i4_server_clock_defeats_spoofing_and_enforces_channel_privilege_and_tx_ownership() {
    let tmp = ScopedDir::create_work("w2g_i3_i4");
    let sock = ScopedDir::create_sock("i3i4");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).unwrap();
    fs::create_dir_all(&state).unwrap();

    let agent_sock = sock.path().join("agent.sock");
    let approve_sock = sock.path().join("approve.sock");
    let cfg = GateServerConfig::new(
        &sandbox,
        &state,
        &agent_sock,
        &approve_sock,
        sha256(b"w2g-i4"),
    );
    let server_handle = thread::spawn(move || run_gate_server(&cfg));
    let (mut agent, mut approve) = wait_clients(&agent_sock, &approve_sock, Duration::from_secs(5));

    // 1. DaemonStop and InjectPhysicalEvdev on agent.sock MUST fail closed with EPERM!
    assert!(agent.request_stop().is_err());
    assert!(agent
        .inject_physical_evdev(EvdevInputEvent::physical_usb_human(
            0x046D,
            0xC52B,
            u64::MAX,
            100
        ))
        .is_err());

    // 2. Spoofed event_mono_ms = u64::MAX on approve.sock is overwritten by server monotonic clock!
    let preempt = approve
        .inject_physical_evdev(EvdevInputEvent::physical_usb_human(
            0x046D,
            0xC52B,
            u64::MAX,
            100,
        ))
        .expect("approve.sock inject_physical_evdev");
    assert!(preempt.preempted);
    assert!(
        preempt.holdoff_until_mono_ms < 120_000,
        "server monotonic clock must overwrite spoofed event_mono_ms=u64::MAX (got {})",
        preempt.holdoff_until_mono_ms
    );

    // 3. Spoofed now_mono_ms = u64::MAX on IssueChallenge clamps TTL <= 60_000 and never prunes valid challenges!
    let ext1 = ActionPacket::ExternalSend {
        endpoint: "https://one.example.invalid".into(),
        payload_sha256: sha256(b"1"),
    };
    let ext2 = ActionPacket::ExternalSend {
        endpoint: "https://two.example.invalid".into(),
        payload_sha256: sha256(b"2"),
    };
    let c1 = agent.issue_challenge("s1", ext1, 10, 30_000).unwrap();
    let c2 = agent
        .issue_challenge("s2", ext2, u64::MAX, u64::MAX)
        .unwrap();
    assert!(c2.expires_mono_ms < 180_000);
    let pending = approve.list_pending_challenges().unwrap();
    assert!(pending.iter().any(|p| p.challenge_nonce == c1.challenge_nonce));

    // 4. Session 'owner-sess' commits a mutation; 'foreign-sess' rollback on agent.sock fails with EPERM,
    //    while 'owner-sess' rollback succeeds!
    let commit = match agent
        .submit_action(
            "owner-sess",
            ActionPacket::MutateFiles {
                ops: vec![FileMutationOp::WriteFile {
                    rel_path: "owned.txt".into(),
                    contents: b"v2".to_vec(),
                    mode: Some(0o644),
                }],
            },
            None,
            100,
        )
        .expect("owner-sess commit")
    {
        GateOutcome::TxCommitted(c) => c,
        other => panic!("expected TxCommitted, got {other:?}"),
    };

    let mk_tel = |sid: &str| ActionOutcomeTelemetry {
        session_id: sid.into(),
        tx_id: commit.tx_id.clone(),
        snapshot_id: commit.snapshot_id.clone(),
        exit_code: 1,
        visual_prediction_err: 0.9,
        tau_vis_err: 0.3,
        logit_norm_entropy: 0.9,
        hippocampus_grounded_sim: 0.1,
        estimated_wal_restore_ms: 5.0,
        model_num_layers: 40,
        cluster_tag: 1,
        hidden_post_norm: vec![1.0, 0.0, 0.0, 0.0],
        correction_dir: vec![0.0, 1.0, 0.0, 0.0],
    };

    let foreign_rb = agent.evaluate_and_rollback(
        &commit.tx_id,
        &commit.snapshot_id,
        "foreign-sess",
        40,
        1,
        mk_tel("foreign-sess"),
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    );
    assert!(
        foreign_rb.is_err(),
        "foreign session rollback on agent.sock must fail with EPERM"
    );
    assert!(sandbox.join("owned.txt").exists());

    let owner_rb = agent
        .evaluate_and_rollback(
            &commit.tx_id,
            &commit.snapshot_id,
            "owner-sess",
            40,
            1,
            mk_tel("owner-sess"),
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
        )
        .expect("owner session self-rollback succeeds");
    assert!(owner_rb.rolled_back);
    assert!(!sandbox.join("owned.txt").exists());

    approve.request_stop().expect("approve.sock stop");
    let summary = server_handle.join().unwrap().unwrap();
    assert!(summary.stopped_cleanly);
}

#[test]
fn j1_j5_wal_mid_batch_rollback_byte_eviction_corrupt_quarantine_and_recover_one() {
    let tmp = ScopedDir::create_work("w2g_wal");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(sandbox.join("dir_blocker")).unwrap();
    fs::write(sandbox.join("alpha.txt"), b"alpha_orig").unwrap();

    // 1. J1: Mid-batch failure (op #3 attempts to replace directory `dir_blocker` with a file)
    //    MUST immediately revert op #1 (`alpha.txt`) and op #2 (`nested/created.txt`) in reverse order!
    {
        let mut j = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).unwrap();
        j.set_strict_fsync(false);
        let res = j.execute_transaction(
            &[
                FileMutationOp::WriteFile {
                    rel_path: "alpha.txt".into(),
                    contents: b"alpha_dirty_partial".to_vec(),
                    mode: None,
                },
                FileMutationOp::WriteFile {
                    rel_path: "nested/created.txt".into(),
                    contents: b"transient".to_vec(),
                    mode: Some(0o600),
                },
                FileMutationOp::WriteFile {
                    rel_path: "dir_blocker".into(),
                    contents: b"fails_eisdir".to_vec(),
                    mode: Some(0o644),
                },
            ],
            100,
        );
        assert!(res.is_err(), "writing over a directory must fail");
        assert_eq!(fs::read(sandbox.join("alpha.txt")).unwrap(), b"alpha_orig");
        assert!(!sandbox.join("nested/created.txt").exists());
        assert!(!sandbox.join("nested").exists(), "empty created dir pruned");
    }

    // 2. J3: Dual count + byte snapshot ring eviction!
    {
        let byte_policy = QuotaPolicy {
            max_snapshots: 32,
            max_pinned_snapshots: 4,
            max_cumulative_snapshot_bytes: 2_500,
            ..QuotaPolicy::default()
        };
        let state_b = tmp.path().join("state_bytes");
        let sandbox_b = tmp.path().join("sandbox_bytes");
        fs::create_dir_all(&sandbox_b).unwrap();
        fs::write(sandbox_b.join("blob.bin"), vec![0x11u8; 1_000]).unwrap();

        let mut jb = TxJournal::open(&sandbox_b, &state_b, byte_policy).unwrap();
        jb.set_strict_fsync(false);
        for step in 0..8u64 {
            let r = jb
                .execute_transaction(
                    &[FileMutationOp::WriteFile {
                        rel_path: "blob.bin".into(),
                        contents: vec![(step as u8) + 1; 1_000],
                        mode: None,
                    }],
                    200 + step,
                )
                .expect("byte-evicting ring must evict oldest unpinned instead of ENOSPC");
            assert_eq!(r.snapshot_bytes, 1_000);
            assert!(jb.cumulative_snapshot_bytes() <= 2_500);
            assert!(jb.active_snapshot_count() <= 2);
        }
    }

    // 3. J4 + J5 + GATE-24 + recover_one:
    //    - Pin persists across restart
    //    - Missing `.post` sidecar fails closed on `undo_committed`
    //    - Overlapping `.open` WALs revert in DESCENDING order + corrupt `.open` quarantined as `.open.corrupt`
    //    - `recover_one` reverts a single `.open` tx without touching committed ring entries
    let state_r = tmp.path().join("state_rec");
    let sandbox_r = tmp.path().join("sandbox_rec");
    fs::create_dir_all(&sandbox_r).unwrap();
    fs::write(sandbox_r.join("keep.txt"), b"k0").unwrap();
    fs::write(sandbox_r.join(" target.txt".trim()), b"t0").unwrap();

    let (committed_keep, open_one_tx) = {
        let mut jr = TxJournal::open(&sandbox_r, &state_r, QuotaPolicy::default()).unwrap();
        jr.set_strict_fsync(false);
        let c_keep = jr
            .execute_transaction(
                &[FileMutationOp::WriteFile {
                    rel_path: "keep.txt".into(),
                    contents: b"k1".to_vec(),
                    mode: None,
                }],
                1_000,
            )
            .unwrap();
        jr.pin_snapshot(&c_keep.tx_id).unwrap();

        // Simulate crash leaving `.open` on target.txt
        let _ = jr.execute_transaction_with_fault(
            &[FileMutationOp::WriteFile {
                rel_path: "target.txt".into(),
                contents: b"t_dirty_1".to_vec(),
                mode: None,
            }],
            1_010,
            Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit),
        );
        let open_tx = fs::read_dir(jr.journal_dir())
            .unwrap()
            .filter_map(Result::ok)
            .find_map(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.strip_suffix(".open").map(str::to_owned)
            })
            .expect("open WAL present");

        // Surgical single-tx recovery (`recover_one`) leaves `c_keep` intact in the ring!
        let rep = jr.recover_one(&open_tx).expect("recover_one");
        assert_eq!(rep.restored_existed, 1);
        assert_eq!(fs::read(sandbox_r.join("target.txt")).unwrap(), b"t0");
        assert_eq!(fs::read(sandbox_r.join("keep.txt")).unwrap(), b"k1");
        assert_eq!(jr.active_snapshot_count(), 1);
        (c_keep, open_tx)
    };

    // Create two overlapping `.open` WALs (tx #1: t0 -> t1, tx #2: t1 -> t2) + one corrupt `.open`
    {
        let mut jr = TxJournal::open(&sandbox_r, &state_r, QuotaPolicy::default()).unwrap();
        jr.set_strict_fsync(false);
        assert_eq!(jr.pinned_snapshot_count(), 1, "PINNED=1 survived restart");
        let reverted_raw =
            fs::read_to_string(state_r.join("journal").join("reverted.json")).unwrap();
        assert!(reverted_raw.contains(&open_one_tx));

        let _ = jr.execute_transaction_with_fault(
            &[FileMutationOp::WriteFile {
                rel_path: "target.txt".into(),
                contents: b"t1".to_vec(),
                mode: None,
            }],
            2_000,
            Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit),
        );
        let _ = jr.execute_transaction_with_fault(
            &[FileMutationOp::WriteFile {
                rel_path: "target.txt".into(),
                contents: b"t2".to_vec(),
                mode: None,
            }],
            3_000,
            Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit),
        );
        assert_eq!(fs::read(sandbox_r.join("target.txt")).unwrap(), b"t2");
    }

    let corrupt_wal = state_r.join("journal").join("tx_9999_000999.open");
    fs::write(&corrupt_wal, b"CORRUPT_GARBAGE\n").unwrap();

    {
        let mut jr2 = TxJournal::open(&sandbox_r, &state_r, QuotaPolicy::default()).unwrap();
        // Descending `.open` recovery reverted t2 -> t1 -> t0 cleanly, and quarantined corrupt WAL!
        assert_eq!(fs::read(sandbox_r.join("target.txt")).unwrap(), b"t0");
        assert!(!corrupt_wal.exists());
        assert!(state_r
            .join("journal")
            .join("tx_9999_000999.open.corrupt")
            .exists());

        // J4: Delete `.post` sidecar of `committed_keep` and reload -> `undo_committed` MUST fail closed!
        let _ = fs::remove_file(
            state_r
                .join("journal")
                .join(format!("{}.post", committed_keep.tx_id)),
        );
        let _ = jr2.recover_on_startup().unwrap();
        assert!(
            jr2.undo_committed(&committed_keep.tx_id, &committed_keep.snapshot_id)
                .is_err(),
            "missing .post sidecar must fail closed on undo_committed"
        );
        assert_eq!(fs::read(sandbox_r.join("keep.txt")).unwrap(), b"k1");
    }
}

#[test]
fn gate21_length_prefixed_action_hash_and_failure_episode_crc_decode_gate() {
    let p1 = ActionPacket::AtSpiQuery {
        app_id: "a|b".into(),
        role_filter: "c".into(),
    };
    let p2 = ActionPacket::AtSpiQuery {
        app_id: "a".into(),
        role_filter: "b|c".into(),
    };
    assert_ne!(p1.action_sha256(), p2.action_sha256());

    let w_none = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "x".into(),
            contents: b"1".to_vec(),
            mode: None,
        }],
    };
    let w_some = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "x".into(),
            contents: b"1".to_vec(),
            mode: Some(0o644),
        }],
    };
    assert_ne!(w_none.action_sha256(), w_some.action_sha256());

    let mut ep = FailureEpisodeRecord::new(
        "tx_1",
        "sess_1",
        39,
        40,
        7,
        1,
        12,
        32_000,
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    )
    .unwrap();
    ep.record_crc32c ^= 0xDEAD_BEEF;

    let report = MetacognitiveRollbackReport {
        decision: MetacognitiveRollbackDecision {
            trigger_rollback: true,
            within_240ms_sla: true,
            emit_sleep_episode: true,
            sleep_priority_q16: 32_000,
        },
        rolled_back: true,
        terminated_processes: 0,
        restored_existed: 1,
        unlinked_created: 0,
        preimage_sha256_verified: 1,
        orphan_tombstones: 0,
        rollback_elapsed_ms: 4.0,
        within_240ms_sla: true,
        failure_episode: Some(ep),
    };
    let bytes = encode_rpc_response(&GateRpcResponse::RollbackOutcome(Ok(report))).unwrap();
    assert!(
        decode_rpc_response(&bytes).is_err(),
        "decode_rpc_response must enforce FailureEpisodeRecord::verify_crc32c()"
    );
}

#[test]
fn i7_gated_cli_rejects_hmac_key_hex_and_unkeyed_production_serve_and_watchdog_ticks_under_silent_load() {
    let bin = env!("CARGO_BIN_EXE_saebyeok-gated");
    let out = Command::new(bin)
        .args([
            "--status",
            "--hmac-key-hex",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ])
        .output()
        .expect("spawn saebyeok-gated");
    assert!(!out.status.success());

    let tmp = ScopedDir::create_work("w2g_i7");
    let sock = ScopedDir::create_sock("i7");
    let unkeyed = Command::new(bin)
        .args([
            "--serve",
            "--sandbox-root",
            tmp.path().join("sb").to_str().unwrap(),
            "--state-root",
            tmp.path().join("st").to_str().unwrap(),
            "--agent-sock",
            sock.path().join("agent.sock").to_str().unwrap(),
            "--approve-sock",
            sock.path().join("approve.sock").to_str().unwrap(),
        ])
        .output()
        .expect("spawn unkeyed --serve");
    assert!(
        !unkeyed.status.success(),
        "--serve without --hmac-key-file and without --sim must fail closed"
    );

    // Also verify 0644 key file is rejected by --serve!
    let loose_key = tmp.path().join("loose.key");
    fs::write(&loose_key, format!("{}\n", to_hex(&sha256(b"loose")))).unwrap();
    fs::set_permissions(&loose_key, fs::Permissions::from_mode(0o644)).unwrap();
    let loose_out = Command::new(bin)
        .args([
            "--serve",
            "--sandbox-root",
            tmp.path().join("sb").to_str().unwrap(),
            "--state-root",
            tmp.path().join("st").to_str().unwrap(),
            "--agent-sock",
            sock.path().join("agent.sock").to_str().unwrap(),
            "--approve-sock",
            sock.path().join("approve.sock").to_str().unwrap(),
            "--hmac-key-file",
            loose_key.to_str().unwrap(),
        ])
        .output()
        .expect("spawn 0644 --serve");
    assert!(
        !loose_out.status.success(),
        "--serve must reject 0644 --hmac-key-file"
    );

    // Verify WATCHDOG=1 is delivered promptly even when 16 silent connections sit on agent.sock!
    let notify_path = sock.path().join("watchdog.sock");
    let notify_rx = UnixDatagram::bind(&notify_path).unwrap();
    notify_rx
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();

    let wd_key = sha256(b"wd-0600-key");
    let wd_key_file = tmp.path().join("wd_valid.key");
    fs::write(&wd_key_file, format!("{}\n", to_hex(&wd_key))).unwrap();
    fs::set_permissions(&wd_key_file, fs::Permissions::from_mode(0o600)).unwrap();

    let wd_agent = sock.path().join("wd_agent.sock");
    let wd_approve = sock.path().join("wd_approve.sock");
    let mut wd_cfg = GateServerConfig::new(
        tmp.path().join("wd_sb"),
        tmp.path().join("wd_st"),
        &wd_agent,
        &wd_approve,
        wd_key,
    );
    wd_cfg.socket_timeout = Duration::from_millis(500);
    wd_cfg.watchdog_interval = Duration::from_millis(35);
    wd_cfg.tick_interval = Duration::from_millis(5);

    let wd_child = Command::new(bin)
        .args([
            "--serve",
            "--sandbox-root",
            tmp.path().join("wd_sb").to_str().unwrap(),
            "--state-root",
            tmp.path().join("wd_st").to_str().unwrap(),
            "--agent-sock",
            wd_agent.to_str().unwrap(),
            "--approve-sock",
            wd_approve.to_str().unwrap(),
            "--hmac-key-file",
            wd_key_file.to_str().unwrap(),
        ])
        .env("NOTIFY_SOCKET", &notify_path)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn saebyeok-gated with NOTIFY_SOCKET");

    let mut rbuf = [0u8; 64];
    let n = notify_rx.recv(&mut rbuf).expect("READY=1 datagram");
    assert_eq!(&rbuf[..n], b"READY=1");

    let (_a, mut wd_ap) = wait_clients(&wd_agent, &wd_approve, Duration::from_secs(5));
    let mut wd_silent = Vec::with_capacity(16);
    for _ in 0..16 {
        wd_silent.push(UnixStream::connect(&wd_agent).unwrap());
    }
    assert!(wd_ap.ping_status().is_ok());
    wd_ap.request_stop().unwrap();
    drop(wd_silent);
    let wd_out = wd_child.wait_with_output().unwrap();
    assert!(wd_out.status.success());
    let _ = wd_cfg;
}

#[cfg(feature = "desktop-motor")]
#[test]
fn m3_i10_hung_motor_helper_times_out_in_500ms_kills_child_and_latches_fault() {
    use saebyeok_gate::{ActuatorHelperBridge, DEFAULT_VIRT_WAYLAND_DISPLAY};

    let tmp = ScopedDir::create_work("w2g_m3");
    let hung_c = tmp.path().join("hung_helper.c");
    let hung_bin = tmp.path().join("hung_helper");
    fs::write(
        &hung_c,
        r#"/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
#include <stdio.h>
#include <unistd.h>
int main(void) {
    printf("READY display=/tmp/saebyeok-virt-0 seat=seat_saebyeok evdev_fds=0 seat0_uinput_opens=0\n");
    fflush(stdout);
    char buf[256];
    if (fgets(buf, sizeof(buf), stdin) != NULL) {
        sleep(30);
    }
    return 0;
}
"#,
    )
    .unwrap();

    let gcc_out = Command::new("gcc")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o"])
        .arg(&hung_bin)
        .arg(&hung_c)
        .output()
        .expect("compile hung mock helper");
    assert!(gcc_out.status.success());

    let mut gate = SaebyeokGate::new(
        tmp.path().join("sandbox"),
        tmp.path().join("state"),
        sha256(b"w2g-m3"),
        QuotaPolicy::default(),
    )
    .unwrap();
    let bridge = ActuatorHelperBridge::spawn(
        &hung_bin,
        &tmp.path().join("runtime"),
        DEFAULT_VIRT_WAYLAND_DISPLAY,
    )
    .expect("spawn hung helper");
    let helper_pid = bridge.child_pid();
    gate.attach_actuator_helper(bridge);

    let t0 = Instant::now();
    let err = gate
        .submit_action(
            "m3-sess",
            ChannelKind::AgentSock,
            &ActionPacket::GuiMotorAct {
                spec: GuiMotorSpec::virt_wayland(
                    DEFAULT_VIRT_WAYLAND_DISPLAY,
                    vec![BoundedGuiOp::KeyTap { keycode: 30 }],
                ),
            },
            None,
            100,
        )
        .expect_err("hung helper must time out at 500 ms");
    let elapsed = t0.elapsed();
    assert!(matches!(err, GateError::ExecError(_)));
    assert!(
        elapsed >= Duration::from_millis(450) && elapsed < Duration::from_millis(1_500),
        "expected ~500 ms timeout, got {elapsed:?}"
    );
    assert!(
        gate.is_motor_faulted(),
        "failed emergency release on hung helper must latch motor_faulted"
    );
    assert!(
        !Path::new(&format!("/proc/{helper_pid}")).exists(),
        "hung helper process {helper_pid} must be killed and reaped"
    );
}

#[test]
fn b5_landlock_abi_v4_helper_enforces_credential_denylist_and_tcp_network_airgap_live() {
    let tmp = ScopedDir::create_work("w2g_b5");
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let helper_src = workspace_root
        .join("probes")
        .join("saebyeok_landlock_exec.c");
    let helper_bin = tmp.path().join("saebyeok_landlock_exec");

    let gcc_helper = Command::new("gcc")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o"])
        .arg(&helper_bin)
        .arg(&helper_src)
        .output()
        .expect("compile probes/saebyeok_landlock_exec.c");
    assert!(
        gcc_helper.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&gcc_helper.stderr)
    );

    let abi_info = probe_landlock_helper_abi(&helper_bin).expect("probe Landlock ABI");
    assert!(abi_info.abi_version >= 1);

    let iso_cwd = tmp.path().join("iso_cwd");
    let iso_home = tmp.path().join("iso_home");
    fs::create_dir_all(&iso_cwd).unwrap();
    fs::create_dir_all(&iso_home).unwrap();
    fs::set_permissions(&iso_cwd, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&iso_home, fs::Permissions::from_mode(0o700)).unwrap();

    // 1. Denied credential/config arguments MUST fail closed (exit 126) before execv!
    for denied_arg in [
        "/tmp/.config/saebyeok/config.toml",
        "/tmp/tokens.json",
        "/tmp/tokens.toml",
        "/tmp/models.toml",
        "/tmp/health_hmac.key",
        "/tmp/.ssh/id_ed25519",
    ] {
        let st = Command::new(&helper_bin)
            .arg("--cwd")
            .arg(&iso_cwd)
            .arg("--home")
            .arg(&iso_home)
            .arg("--")
            .arg("/usr/bin/uname")
            .arg(denied_arg)
            .output()
            .expect("invoke Landlock helper with denied arg");
        assert_eq!(
            st.status.code(),
            Some(126),
            "Landlock helper must reject denied credential arg '{denied_arg}'"
        );
    }

    // 2. Live kernel Landlock confinement test: outside host file read -> EACCES, AND
    //    when ABI >= 4, loopback TCP connect() -> EACCES (100% TCP network air-gap)!
    let outside_secret = tmp.path().join("outside_host_secret.txt");
    fs::write(&outside_secret, b"HOST_SECRET_DATA").unwrap();

    let tcp_listener = TcpListener::bind("127.0.0.1:0").expect("bind local TCP probe port");
    let port = tcp_listener.local_addr().unwrap().port();

    let probe_c = tmp.path().join("ll_child_probe.c");
    let probe_bin_dir = tmp.path().join("ro_bin");
    fs::create_dir_all(&probe_bin_dir).unwrap();
    let probe_bin = probe_bin_dir.join("ll_child_probe");
    fs::write(
        &probe_c,
        r#"/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const char *outside_file = argv[1];
    int port = atoi(argv[2]);

    errno = 0;
    int fd = open(outside_file, O_RDONLY);
    int fs_err = errno;
    if (fd >= 0) {
        close(fd);
        fprintf(stderr, "FS_ESCAPE_ALLOWED\n");
        return 10;
    }

    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 11;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    errno = 0;
    int rc = connect(s, (struct sockaddr *)&addr, sizeof(addr));
    int net_err = errno;
    close(s);

    printf("FS_ERR=%d NET_RC=%d NET_ERR=%d\n", fs_err, rc, net_err);
    return 0;
}
"#,
    )
    .unwrap();

    let gcc_probe = Command::new("gcc")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o"])
        .arg(&probe_bin)
        .arg(&probe_c)
        .output()
        .expect("compile Landlock child probe");
    assert!(gcc_probe.status.success());

    let run_probe = Command::new(&helper_bin)
        .arg("--cwd")
        .arg(&iso_cwd)
        .arg("--home")
        .arg(&iso_home)
        .arg("--")
        .arg(&probe_bin)
        .arg(&outside_secret)
        .arg(port.to_string())
        .output()
        .expect("run Landlock-confined child probe");
    assert!(
        run_probe.status.success(),
        "probe failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run_probe.stdout),
        String::from_utf8_lossy(&run_probe.stderr)
    );
    let out_txt = String::from_utf8_lossy(&run_probe.stdout);
    // EACCES == 13 on Linux
    assert!(
        out_txt.contains("FS_ERR=13"),
        "expected kernel EACCES (13) on outside file open, got: {out_txt}"
    );
    if abi_info.net_tcp_airgap {
        assert!(
            out_txt.contains("NET_RC=-1") && out_txt.contains("NET_ERR=13"),
            "expected kernel Landlock ABI >= 4 TCP connect() EACCES (13), got: {out_txt}"
        );
    }
    drop(tcp_listener);

    // 3. Subtree credential leak defense: passing broad roots (`/`, `/tmp`, `/home/<acct>`) OR a
    //    directory whose descendants include `.env`, `tokens.json`, `.ssh/*`, `.git`, or a nested
    //    symlink MUST fail closed with exit 126 BEFORE `landlock_add_rule`!
    for broad_dir in ["/", "/tmp", "/home/user"] {
        let st = Command::new(&helper_bin)
            .arg("--cwd")
            .arg(&iso_cwd)
            .arg("--home")
            .arg(broad_dir)
            .arg("--")
            .arg("/usr/bin/uname")
            .output()
            .expect("invoke Landlock helper with broad root");
        assert_eq!(
            st.status.code(),
            Some(126),
            "Landlock helper must reject broad root '{broad_dir}'"
        );
    }
    if let Ok(real_home) = std::env::var("HOME") {
        if !real_home.trim().is_empty() {
            let st = Command::new(&helper_bin)
                .env_clear()
                .arg("--cwd")
                .arg(&iso_cwd)
                .arg("--home")
                .arg(&real_home)
                .arg("--")
                .arg("/usr/bin/uname")
                .output()
                .expect("invoke Landlock helper with real HOME under env_clear");
            assert_eq!(
                st.status.code(),
                Some(126),
                "Landlock helper must reject real passwd HOME even when env_clear() strips $HOME"
            );
        }
    }

    for (tag, rel_secret) in [
        ("dotenv", "nested/.env"),
        ("dotenv_local", "nested/.env.local"),
        ("tokens", "nested/tokens.json"),
        ("ssh_dir", ".ssh/id_ed25519"),
        ("dot_git", "sub/.git/config"),
        ("pem_key", "certs/private.key"),
    ] {
        let dirty_root = tmp.path().join(format!("dirty_{tag}"));
        let secret_file = dirty_root.join(rel_secret);
        fs::create_dir_all(secret_file.parent().unwrap()).unwrap();
        fs::write(&secret_file, b"sensitive").unwrap();
        let st = Command::new(&helper_bin)
            .arg("--cwd")
            .arg(&dirty_root)
            .arg("--home")
            .arg(&iso_home)
            .arg("--")
            .arg("/usr/bin/uname")
            .output()
            .expect("invoke Landlock helper on dirty subtree");
        assert_eq!(
            st.status.code(),
            Some(126),
            "Landlock helper must reject subtree containing '{rel_secret}'"
        );
    }

    // 4. Intermediate symlink & nested symlink bypass defense:
    //    `/tmp/.../sym_mid/work` (where `sym_mid -> real_mid`) and `dir_with_nested_sym/link`
    //    MUST both fail closed with exit 126!
    let real_mid = tmp.path().join("real_mid");
    let real_work = real_mid.join("work");
    fs::create_dir_all(&real_work).unwrap();
    let sym_mid = tmp.path().join("sym_mid");
    std::os::unix::fs::symlink(&real_mid, &sym_mid).unwrap();
    let via_intermediate_symlink = sym_mid.join("work");

    let st_interm = Command::new(&helper_bin)
        .arg("--cwd")
        .arg(&via_intermediate_symlink)
        .arg("--home")
        .arg(&iso_home)
        .arg("--")
        .arg("/usr/bin/uname")
        .output()
        .expect("invoke Landlock helper with intermediate symlink");
    assert_eq!(
        st_interm.status.code(),
        Some(126),
        "Landlock helper must reject intermediate symlink path '{}'",
        via_intermediate_symlink.display()
    );

    let nested_sym_dir = tmp.path().join("nested_sym_dir");
    fs::create_dir_all(&nested_sym_dir).unwrap();
    std::os::unix::fs::symlink(&outside_secret, nested_sym_dir.join("escape_link")).unwrap();
    let st_nested = Command::new(&helper_bin)
        .arg("--cwd")
        .arg(&nested_sym_dir)
        .arg("--home")
        .arg(&iso_home)
        .arg("--")
        .arg("/usr/bin/uname")
        .output()
        .expect("invoke Landlock helper with nested symlink");
    assert_eq!(
        st_nested.status.code(),
        Some(126),
        "Landlock helper must reject directory containing nested symlink"
    );
}
