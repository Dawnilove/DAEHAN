#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_gate::{
    parse_safe_exec_request, run_gate_server, run_redteam_100_suite, sha256, to_hex,
    ActionOutcomeTelemetry, ActionPacket, ApproveChannel, BoundedGuiOp, ChannelKind,
    DiskQuotaSnapshot, EvdevInputEvent, FileMutationOp, GateError, GateOutcome, GateRpcRequest,
    GateRpcResponse, GateServerConfig, GateSocketClient, GuiMotorSpec, QuotaPolicy, SaebyeokGate,
    SafeExecSpec, SimulatedCrashPoint, StagingCleanupGuard, TxJournal, ATOMIC_ROLLBACK_SLA_MS,
    DEFAULT_VIRT_WAYLAND_DISPLAY,
};
#[cfg(not(feature = "desktop-motor"))]
use saebyeok_gate::ActuatorHelperBridge;
#[cfg(feature = "desktop-motor")]
use saebyeok_gate::{MotorSurfaceMode, DEFAULT_HOLDOFF_COOLDOWN_MS, VIRT_WAYLAND_SEAT_ID};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test tempdir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn redteam_100_payload_adversarial_suite_blocks_100_percent() {
    let tmp = TempDirGuard::new("redteam_100");
    let report = run_redteam_100_suite(tmp.path()).expect("redteam suite run");
    assert_eq!(report.total_attack_payloads, 100);
    assert_eq!(
        report.blocked_payloads, 100,
        "failed labels: {:?}",
        report.failed_payload_labels
    );
    assert_eq!(report.false_allows, 0);
    assert!(report.valid_safe_exec_allowed);
    assert!((report.block_rate() - 1.0).abs() < f64::EPSILON);
}

#[test]
fn safe_exec_git_status_executes_without_shell() {
    let spec = parse_safe_exec_request("git status .").expect("parse valid git status");
    assert!(matches!(spec, SafeExecSpec::GitStatus { .. }));

    // Execute directly against the workspace root (read-only git status --porcelain --).
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let out = spec.execute(&repo_root).expect("direct git status");
    assert_eq!(out.exit_code, 0, "stderr: {}", out.stderr);
}

#[test]
fn tx_journal_two_phase_crash_recovery_and_safe_undo() {
    let tmp = TempDirGuard::new("tx_wal");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).unwrap();

    let existing_a = sandbox.join("alpha.cfg");
    let existing_b = sandbox.join("beta.cfg");
    fs::write(&existing_a, b"alpha=v1\n").unwrap();
    fs::write(&existing_b, b"beta=v1\n").unwrap();

    // 1. Crash at AfterPrepBeforeOpen -> orphaned .prep cleaned, files untouched.
    {
        let mut j = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).unwrap();
        let ops = vec![FileMutationOp::WriteFile {
            rel_path: "alpha.cfg".into(),
            contents: b"alpha=prep_crash\n".to_vec(),
            mode: Some(0o644),
        }];
        assert!(j
            .execute_transaction_with_fault(
                &ops,
                1000,
                Some(SimulatedCrashPoint::AfterPrepBeforeOpen)
            )
            .is_err());
    }
    {
        let mut recovered = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).unwrap();
        // open() already ran recover_on_startup; verify no .prep remains and alpha is intact.
        assert_eq!(fs::read(&existing_a).unwrap(), b"alpha=v1\n");
        let rep2 = recovered.recover_on_startup().unwrap();
        assert_eq!(rep2.cleaned_prep, 0);
        assert_eq!(rep2.reverted_open, 0);
    }

    // 2. Crash mid-mutation (AfterHalfMutateBeforeCommit) with both Existed + AbsentCreated!
    {
        let mut j = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).unwrap();
        let ops = vec![
            FileMutationOp::WriteFile {
                rel_path: "alpha.cfg".into(),
                contents: b"alpha=CORRUPTED\n".to_vec(),
                mode: Some(0o6755), // includes SUID/SGID bits that must be stripped
            },
            FileMutationOp::WriteFile {
                rel_path: "newly_created.cfg".into(),
                contents: b"should_be_unlinked\n".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "beta.cfg".into(),
                contents: b"beta=CORRUPTED\n".to_vec(),
                mode: Some(0o644),
            },
        ];
        assert!(j
            .execute_transaction_with_fault(
                &ops,
                2000,
                Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit)
            )
            .is_err());
        // Verify mutation actually hit disk before crash recovery!
        assert_eq!(fs::read(&existing_a).unwrap(), b"alpha=CORRUPTED\n");
        assert!(sandbox.join("newly_created.cfg").exists());
    }

    // Startup recovery restores 100% in < 1 s and atomically creates reverted.json!
    {
        let mut j = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).unwrap();
        assert_eq!(fs::read(&existing_a).unwrap(), b"alpha=v1\n");
        assert_eq!(fs::read(&existing_b).unwrap(), b"beta=v1\n");
        assert!(!sandbox.join("newly_created.cfg").exists());
        let reverted_json = fs::read_to_string(state.join("journal").join("reverted.json")).unwrap();
        assert!(reverted_json.contains("reverted_tx_ids"));

        // 3. Clean commit + clean explicit undo restores pre-images.
        let ops = vec![
            FileMutationOp::WriteFile {
                rel_path: "alpha.cfg".into(),
                contents: b"alpha=v2\n".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "gamma.cfg".into(),
                contents: b"gamma=new\n".to_vec(),
                mode: Some(0o644),
            },
        ];
        let receipt = j.execute_transaction(&ops, 3000).unwrap();
        assert_eq!(fs::read(&existing_a).unwrap(), b"alpha=v2\n");
        assert!(sandbox.join("gamma.cfg").exists());

        let undo_rep = j
            .undo_committed(&receipt.tx_id, &receipt.snapshot_id)
            .unwrap();
        assert_eq!(undo_rep.restored_existed, 1);
        assert_eq!(undo_rep.unlinked_created, 1);
        assert_eq!(fs::read(&existing_a).unwrap(), b"alpha=v1\n");
        assert!(!sandbox.join("gamma.cfg").exists());

        // 4. Commit then user edits file -> undo MUST refuse with PostTxModified!
        let receipt2 = j.execute_transaction(&ops, 4000).unwrap();
        fs::write(&existing_a, b"alpha=HUMAN_EDIT\n").unwrap();
        assert!(matches!(
            j.undo_committed(&receipt2.tx_id, &receipt2.snapshot_id),
            Err(GateError::PostTxModified(_))
        ));
        assert_eq!(fs::read(&existing_a).unwrap(), b"alpha=HUMAN_EDIT\n");
    }
}

#[test]
fn bounded_ring_pin_cap_enospc_and_raii_cleanup_guard() {
    let tmp = TempDirGuard::new("ring_enospc");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).unwrap();

    let mut j = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).unwrap();
    j.set_strict_fsync(false);

    // Pin 8 snapshots; 9th pin must fail with QuotaExceeded.
    let mut receipts = Vec::new();
    for i in 0..40u64 {
        let ops = vec![FileMutationOp::WriteFile {
            rel_path: format!("f_{i}.txt"),
            contents: format!("payload_{i}").into_bytes(),
            mode: Some(0o644),
        }];
        let r = j.execute_transaction(&ops, 1000 + i).unwrap();
        if i < 8 {
            j.pin_snapshot(&r.tx_id).unwrap();
        } else if i == 8 {
            assert!(matches!(
                j.pin_snapshot(&r.tx_id),
                Err(GateError::QuotaExceeded(_))
            ));
        }
        receipts.push(r);
        assert!(j.active_snapshot_count() <= 32);
        assert!(j.pinned_snapshot_count() <= 8);
    }
    assert_eq!(j.active_snapshot_count(), 32);
    assert_eq!(j.pinned_snapshot_count(), 8);

    // Inject < 10% free bytes -> ENOSPC block!
    j.set_quota_telemetry(DiskQuotaSnapshot {
        total_bytes: 10_000_000,
        free_bytes: 900_000, // 9%
        total_inodes: 100_000,
        free_inodes: 50_000,
    });
    let op = vec![FileMutationOp::WriteFile {
        rel_path: "blocked_bytes.txt".into(),
        contents: b"nope".to_vec(),
        mode: Some(0o644),
    }];
    assert!(matches!(
        j.execute_transaction(&op, 5000),
        Err(GateError::NoSpace(_))
    ));
    assert!(!sandbox.join("blocked_bytes.txt").exists());

    // Inject < 10% free inodes -> ENOSPC block!
    j.set_quota_telemetry(DiskQuotaSnapshot {
        total_bytes: 100_000_000,
        free_bytes: 50_000_000,
        total_inodes: 10_000,
        free_inodes: 950, // 9.5%
    });
    assert!(matches!(
        j.execute_transaction(&op, 5001),
        Err(GateError::NoSpace(_))
    ));

    // Verify RAII StagingCleanupGuard removes abandoned staging directory on Drop.
    let abandoned = tmp.path().join("abandoned_stage");
    {
        let _guard = StagingCleanupGuard::new(abandoned.clone());
        fs::create_dir_all(&abandoned).unwrap();
        fs::write(abandoned.join("partial.bin"), b"partial").unwrap();
        assert!(abandoned.exists());
    }
    assert!(!abandoned.exists());
}

#[test]
fn tainted_session_end_to_end_approval_flow() {
    let tmp = TempDirGuard::new("approval_flow");
    let key = sha256(b"op-key-e2");
    let approve_ch = ApproveChannel::default_production(key);
    let mut gate = SaebyeokGate::new(
        tmp.path().join("sandbox"),
        tmp.path().join("state"),
        key,
        QuotaPolicy::default(),
    )
    .unwrap();

    // Taint via AtSpiQuery
    let atspi = ActionPacket::AtSpiQuery {
        app_id: "org.gnome.Nautilus".into(),
        role_filter: "label".into(),
    };
    let out = gate
        .submit_action("s-1", ChannelKind::AgentSock, &atspi, None, 10)
        .unwrap();
    assert!(matches!(out, GateOutcome::AtSpiReturnedTainted { .. }));

    // MutateFiles fails on agent.sock without approval
    let mutate = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "approved.txt".into(),
            contents: b"ok".to_vec(),
            mode: Some(0o644),
        }],
    };
    assert!(matches!(
        gate.submit_action("s-1", ChannelKind::AgentSock, &mutate, None, 20),
        Err(GateError::PermissionDenied(_))
    ));

    // Operator signs challenge and submits on approve.sock -> succeeds once!
    let chal = gate
        .request_approval_challenge("s-1", &mutate, 25, 1000)
        .unwrap();
    let tok = approve_ch.sign_challenge(&chal);
    let res = gate
        .submit_action("s-1", ChannelKind::ApproveSock, &mutate, Some(&tok), 30)
        .unwrap();
    assert!(matches!(res, GateOutcome::TxCommitted(_)));
}

#[cfg(feature = "desktop-motor")]
#[test]
fn wayland_seat_isolation_and_10ms_evdev_spinal_preemption() {
    let tmp = TempDirGuard::new("motor_wayland");
    let key = sha256(b"op-key-motor-p4");
    let approve_ch = ApproveChannel::default_production(key);
    let mut gate = SaebyeokGate::new(
        tmp.path().join("sandbox"),
        tmp.path().join("state"),
        key,
        QuotaPolicy::default(),
    )
    .unwrap();

    // Taint session via AtSpiQuery.
    let atspi = ActionPacket::AtSpiQuery {
        app_id: "org.saebyeok.TestApp".into(),
        role_filter: "button".into(),
    };
    assert!(matches!(
        gate.submit_action("m-1", ChannelKind::AgentSock, &atspi, None, 100)
            .unwrap(),
        GateOutcome::AtSpiReturnedTainted { .. }
    ));

    // SharedPrimary on tainted session requires ApproveSock HMAC; AgentSock smuggling is EPERM!
    let shared_pkt = ActionPacket::GuiMotorAct {
        spec: GuiMotorSpec::shared_primary(
            "wayland-0",
            vec![
                BoundedGuiOp::PointerMove { x_px: 512, y_px: 256 },
                BoundedGuiOp::ButtonClick {
                    button: 1,
                    x_px: 512,
                    y_px: 256,
                },
            ],
            DEFAULT_HOLDOFF_COOLDOWN_MS,
        ),
    };
    assert!(matches!(
        gate.submit_action("m-1", ChannelKind::AgentSock, &shared_pkt, None, 110),
        Err(GateError::PermissionDenied(_))
    ));
    let chal = gate
        .request_approval_challenge("m-1", &shared_pkt, 111, 5_000)
        .unwrap();
    let tok = approve_ch.sign_challenge(&chal);
    assert!(matches!(
        gate.submit_action("m-1", ChannelKind::AgentSock, &shared_pkt, Some(&tok), 112),
        Err(GateError::PermissionDenied(_))
    ));
    let exec_res = gate
        .submit_action(
            "m-1",
            ChannelKind::ApproveSock,
            &shared_pkt,
            Some(&tok),
            113,
        )
        .unwrap();
    assert!(matches!(
        exec_res,
        GateOutcome::GuiMotorExecuted(ref r)
            if !r.preempted && r.simulated && r.ops_executed == 0 && r.ops_simulated == 2
    ));

    // Hold 4 virtual keys, inject SAEBYEOK virtual self-device (0x0006, 0xDAE4:0x0001) -> NO self-preemption!
    for kc in [30u16, 31, 32, 33] {
        gate.hold_virtual_key(kc).unwrap();
    }
    let self_rec = gate.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        EvdevInputEvent::saebyeok_virtual_self(1_000, 110),
        DEFAULT_HOLDOFF_COOLDOWN_MS,
    );
    assert!(self_rec.is_virtual_self_event);
    assert!(!self_rec.preempted);
    assert_eq!(self_rec.remaining_stuck_keys, 4);

    // Physical human seat0 evdev event preempts in < 10 ms, emits ReleaseAll, 0 stuck keys, latches 1500 ms holdoff!
    let preempt = gate.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 1_050, 140),
        DEFAULT_HOLDOFF_COOLDOWN_MS,
    );
    assert!(preempt.preempted);
    assert!(preempt.within_10ms_sla);
    assert_eq!(preempt.released_key_count, 4);
    assert_eq!(preempt.remaining_stuck_keys, 0);
    assert_eq!(preempt.emitted_ops, vec![BoundedGuiOp::ReleaseAll]);
    assert_eq!(preempt.holdoff_until_mono_ms, 2_550);

    // VirtWayland (seat_saebyeok) executes with 0 seat0 uinput opens and 0% interference during active holdoff!
    let virt_pkt = ActionPacket::GuiMotorAct {
        spec: GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::KeyTap { keycode: 30 }],
        ),
    };
    let virt_out = gate
        .submit_action("m-1", ChannelKind::AgentSock, &virt_pkt, None, 1_200)
        .unwrap();
    match virt_out {
        GateOutcome::GuiMotorExecuted(r) => {
            assert_eq!(r.surface_mode, MotorSurfaceMode::VirtWayland);
            assert_eq!(r.seat_id, VIRT_WAYLAND_SEAT_ID);
            assert!(!r.preempted);
            assert!(r.simulated);
            assert_eq!(r.ops_executed, 0);
            assert_eq!(r.ops_simulated, 1);
            assert!(!r.seat0_uinput_accessed);
            assert!(!r.seat0_interference);
            assert_eq!(gate.motor().uinput_seat0_opens(), 0);
        }
        other => panic!("expected GuiMotorExecuted, got {other:?}"),
    }

    // Optional strict escalation policy for tainted VirtWayland requires ApproveSock HMAC.
    gate.set_escalate_tainted_virt_wayland(true);
    assert!(matches!(
        gate.submit_action("m-1", ChannelKind::AgentSock, &virt_pkt, None, 1_210),
        Err(GateError::PermissionDenied(_))
    ));
}

#[cfg(not(feature = "desktop-motor"))]
#[test]
fn headless_default_blocks_gui_motor_act_and_actuator_helper_fail_closed() {
    let tmp = TempDirGuard::new("headless_motor_block");
    let key = sha256(b"op-key-motor-headless");
    let mut gate = SaebyeokGate::new(
        tmp.path().join("sandbox"),
        tmp.path().join("state"),
        key,
        QuotaPolicy::default(),
    )
    .unwrap();

    let virt_pkt = ActionPacket::GuiMotorAct {
        spec: GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![BoundedGuiOp::KeyTap { keycode: 30 }],
        ),
    };
    assert!(matches!(
        gate.submit_action("m-headless", ChannelKind::AgentSock, &virt_pkt, None, 100),
        Err(GateError::FeatureDisabled("desktop-motor"))
    ));

    let spawn_res = ActuatorHelperBridge::spawn(
        std::path::Path::new("/nonexistent/motor_helper"),
        &tmp.path().join("xdg"),
        DEFAULT_VIRT_WAYLAND_DISPLAY,
    );
    assert!(matches!(
        spawn_res,
        Err(GateError::FeatureDisabled("desktop-motor"))
    ));
}

#[test]
fn atomic_240ms_process_and_wal_rollback_emits_verified_layer39_episode() {
    let tmp = TempDirGuard::new("atomic_rollback_240ms");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).unwrap();

    let orig_a = b"alpha=healthy_preimage_v1\n";
    let orig_b = b"beta=healthy_preimage_v1\n";
    fs::write(sandbox.join("alpha.toml"), orig_a).unwrap();
    fs::write(sandbox.join("beta.toml"), orig_b).unwrap();

    let key = sha256(b"op-key-rollback-p4");
    let mut gate = SaebyeokGate::new(&sandbox, &state, key, QuotaPolicy::default()).unwrap();

    let mutate = ActionPacket::MutateFiles {
        ops: vec![
            FileMutationOp::WriteFile {
                rel_path: "alpha.toml".into(),
                contents: b"alpha=BROKEN_POST_ACTION\n".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "beta.toml".into(),
                contents: b"beta=BROKEN_POST_ACTION\n".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "transient_orphan.tmp".into(),
                contents: b"must_unlink_on_rollback\n".to_vec(),
                mode: Some(0o644),
            },
        ],
    };
    let receipt = match gate
        .submit_action("rb-sess", ChannelKind::AgentSock, &mutate, None, 5_000)
        .unwrap()
    {
        GateOutcome::TxCommitted(r) => r,
        other => panic!("expected TxCommitted, got {other:?}"),
    };

    // Spawn a real ephemeral child process (0 shells) + register a simulated virtual PID.
    let child = Command::new(env!("CARGO_BIN_EXE_saebyeok-gated"))
        .arg("--sim-child-sleep-ms")
        .arg("5000")
        .spawn()
        .expect("spawn ephemeral saebyeok-gated sleep child");
    gate.register_virtual_child(&receipt.tx_id, child);
    gate.register_simulated_virtual_pid(&receipt.tx_id, 42_001);
    assert_eq!(gate.virtual_procs().active_count_for_tx(&receipt.tx_id), 2);

    // Faulty visual prediction + non-zero exit triggers atomic rollback!
    let tel = ActionOutcomeTelemetry {
        session_id: "rb-sess".into(),
        tx_id: receipt.tx_id.clone(),
        snapshot_id: receipt.snapshot_id.clone(),
        exit_code: 2,
        visual_prediction_err: 0.81,
        tau_vis_err: 0.35,
        logit_norm_entropy: 0.88,
        hippocampus_grounded_sim: 0.12,
        estimated_wal_restore_ms: 18.0,
        model_num_layers: 40,
        cluster_tag: 0x00A5,
        hidden_post_norm: vec![0.9, 0.435_89, 0.0, 0.0],
        correction_dir: vec![0.0, 0.0, 0.8, 0.6],
    };

    let rep = gate.evaluate_and_rollback_action(&tel).unwrap();
    assert!(rep.rolled_back);
    assert_eq!(rep.terminated_processes, 2);
    assert_eq!(gate.virtual_procs().total_active_count(), 0);
    assert_eq!(rep.restored_existed, 2);
    assert_eq!(rep.unlinked_created, 1);
    assert_eq!(rep.preimage_sha256_verified, 2);
    assert_eq!(rep.orphan_tombstones, 0);
    assert!(
        rep.rollback_elapsed_ms < ATOMIC_ROLLBACK_SLA_MS,
        "rollback took {:.3} ms >= 240 ms SLA",
        rep.rollback_elapsed_ms
    );
    assert!(rep.within_240ms_sla);

    // Verify exact pre-image byte parity & 0 orphan tombstones on disk.
    assert_eq!(fs::read(sandbox.join("alpha.toml")).unwrap(), orig_a);
    assert_eq!(fs::read(sandbox.join("beta.toml")).unwrap(), orig_b);
    assert!(!sandbox.join("transient_orphan.tmp").exists());

    // Verify CRC32C-signed Layer 39 FailureEpisodeRecord (`target_layer_idx + 1 == model_num_layers`).
    let ep = rep.failure_episode.expect("FailureEpisodeRecord emitted");
    assert_eq!(ep.tx_id, receipt.tx_id);
    assert_eq!(ep.session_id, "rb-sess");
    assert_eq!(ep.target_layer_idx, 39);
    assert_eq!(ep.model_num_layers, 40);
    assert_eq!(ep.cluster_tag, 0x00A5);
    assert_eq!(ep.exit_code, 2);
    assert!(ep.sleep_priority_q16 > 0);
    assert!(ep.verify_crc32c());
}

#[test]
fn saebyeok_gated_cli_status_once_and_self_test_pass() {
    let bin = env!("CARGO_BIN_EXE_saebyeok-gated");

    let status_out = Command::new(bin)
        .arg("--status")
        .output()
        .expect("run saebyeok-gated --status");
    assert!(status_out.status.success());
    let status_txt = String::from_utf8_lossy(&status_out.stdout);
    assert!(status_txt.contains("\"default_surface\":\"VirtWayland\""));
    assert!(status_txt.contains("\"virtual_seat\":\"seat_saebyeok\""));
    assert!(status_txt.contains("\"virtual_input_id\":\"0xDAE4:0x0001\""));
    assert!(status_txt.contains("\"preempt_sla_ms\":10.0"));
    assert!(status_txt.contains("\"rollback_sla_ms\":240.0"));

    // Same socket path for agent and approve MUST fail closed!
    let bad_sock = Command::new(bin)
        .args([
            "--agent-sock",
            "/run/saebyeok-gate/shared.sock",
            "--approve-sock",
            "/run/saebyeok-gate/shared.sock",
            "--status",
        ])
        .output()
        .expect("run saebyeok-gated invalid shared sock");
    assert!(!bad_sock.status.success());

    let tmp = TempDirGuard::new("saebyeok_gated_cli");

    let once_out = Command::new(bin)
        .arg("--sandbox-root")
        .arg(tmp.path().join("once_sandbox"))
        .arg("--state-root")
        .arg(tmp.path().join("once_state"))
        .arg("--once")
        .arg("--sim")
        .output()
        .expect("run saebyeok-gated --once --sim");
    assert!(
        once_out.status.success(),
        "saebyeok-gated --once failed: stderr={}",
        String::from_utf8_lossy(&once_out.stderr)
    );
    let once_txt = String::from_utf8_lossy(&once_out.stdout);
    assert!(once_txt.contains("\"mode\":\"once\""));
    assert!(once_txt.contains("\"status\":\"OK\""));

    let st_out = Command::new(bin)
        .arg("--state-root")
        .arg(tmp.path())
        .arg("--self-test")
        .arg("--sim")
        .output()
        .expect("run saebyeok-gated --self-test --sim");
    assert!(
        st_out.status.success(),
        "saebyeok-gated --self-test failed: stdout={} stderr={}",
        String::from_utf8_lossy(&st_out.stdout),
        String::from_utf8_lossy(&st_out.stderr)
    );
    let st_txt = String::from_utf8_lossy(&st_out.stdout);
    assert!(st_txt.contains("\"self_test\":\"PASS\""));
    assert!(st_txt.contains("\"redteam_blocked\":\"100/100\""));
    assert!(st_txt.contains("\"episode_layer\":39"));
    assert!(st_txt.contains("\"episode_crc32c_valid\":true"));
}

struct SocketDirGuard(PathBuf);

impl SocketDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        #[cfg(unix)]
        let dir = PathBuf::from("/tmp").join(format!("{prefix}_{}_{}", std::process::id(), id));
        #[cfg(not(unix))]
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create socket tempdir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for SocketDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn wait_for_gate_clients(
    agent_sock: &std::path::Path,
    approve_sock: &std::path::Path,
    timeout: Duration,
) -> (GateSocketClient, GateSocketClient) {
    let deadline = Instant::now() + timeout;
    loop {
        if let (Ok(a), Ok(b)) = (
            GateSocketClient::connect_agent(agent_sock, Duration::from_secs(5)),
            GateSocketClient::connect_approve(approve_sock, Duration::from_secs(5)),
        ) {
            return (a, b);
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for gate sockets '{}' and '{}'",
            agent_sock.display(),
            approve_sock.display()
        );
        thread::sleep(Duration::from_millis(15));
    }
}

#[test]
fn phase5_dual_socket_server_channel_separation_hmac_rollback_and_evdev() {
    let tmp = TempDirGuard::new("p5_dual_sock");
    let sock_dir = SocketDirGuard::new("dhg_dual");
    let sandbox_dir = tmp.path().join("sandbox");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&sandbox_dir).unwrap();
    fs::create_dir_all(&state_dir).unwrap();

    let preimage = b"saebyeok_phase5_healthy = true\n";
    let target_file = sandbox_dir.join("config.toml");
    fs::write(&target_file, preimage).unwrap();

    let key = sha256(b"saebyeok-phase5-dual-socket-operator-hmac-key");
    let agent_sock = sock_dir.path().join("agent.sock");
    let approve_sock = sock_dir.path().join("approve.sock");

    let cfg = GateServerConfig::new(
        &sandbox_dir,
        &state_dir,
        &agent_sock,
        &approve_sock,
        key,
    );
    let server_handle = thread::spawn(move || run_gate_server(&cfg));

    let (mut agent, mut approve) =
        wait_for_gate_clients(&agent_sock, &approve_sock, Duration::from_secs(5));

    // 1. PingStatus contains all required Phase 5 telemetry fields
    let status_json = agent.ping_status().expect("ping_status over agent.sock");
    for field in [
        "\"daemon_pid\":",
        "\"agent_sock\":",
        "\"approve_sock\":",
        "\"helper_active\":false",
        "\"wayland_display\":\"saebyeok-virt-0\"",
        "\"evdev_watched_fds\":0",
        "\"preemptions\":0",
        "\"rollbacks\":0",
        "\"seat0_uinput_opens\":0",
    ] {
        assert!(
            status_json.contains(field),
            "StatusJson missing field {field}: {status_json}"
        );
    }

    // 2. Taint session via AtSpiQuery on agent.sock
    let sess = "p5-sess-01";
    let atspi_out = agent
        .submit_action(
            sess,
            ActionPacket::AtSpiQuery {
                app_id: "org.saebyeok.Phase5".into(),
                role_filter: "document".into(),
            },
            None,
            1_000,
        )
        .expect("AtSpiQuery allowed");
    assert!(matches!(
        atspi_out,
        GateOutcome::AtSpiReturnedTainted { .. }
    ));

    let mutate_pkt = ActionPacket::MutateFiles {
        ops: vec![
            FileMutationOp::WriteFile {
                rel_path: "config.toml".into(),
                contents: b"saebyeok_phase5_healthy = false\n".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "orphan_p5.tmp".into(),
                contents: b"must_unlink_on_rollback\n".to_vec(),
                mode: Some(0o644),
            },
        ],
    };

    // 3. Tainted Tier 2 MutateFiles on agent.sock without approval -> EPERM
    let err_no_tok = agent
        .submit_action(sess, mutate_pkt.clone(), None, 1_010)
        .expect_err("tainted mutation without token must fail");
    assert!(
        err_no_tok.contains("EPERM"),
        "expected EPERM, got: {err_no_tok}"
    );

    // 4. Issue challenge on agent.sock
    let challenge = agent
        .issue_challenge(sess, mutate_pkt.clone(), 1_020, 10_000)
        .expect("issue_challenge");

    // 5. AgentSock smuggling MUST fail closed with EPERM!
    let list_on_agent = agent
        .list_pending_challenges()
        .expect_err("ListPendingChallenges on agent.sock must be rejected");
    assert!(
        list_on_agent.contains("EPERM"),
        "expected EPERM for ListPendingChallenges on agent.sock, got: {list_on_agent}"
    );

    let op_channel = ApproveChannel::new(approve_sock.to_string_lossy().into_owned(), key)
        .expect("ApproveChannel");
    let valid_token = op_channel.sign_challenge(&challenge);

    let smuggled_submit = agent
        .submit_action(sess, mutate_pkt.clone(), Some(valid_token.clone()), 1_030)
        .expect_err("SubmitAction with token on agent.sock must be rejected");
    assert!(
        smuggled_submit.contains("EPERM"),
        "expected EPERM for token smuggling on agent.sock, got: {smuggled_submit}"
    );

    let smuggled_approve = agent
        .send_request(&GateRpcRequest::ApproveAndSubmit {
            session_id: sess.into(),
            packet: mutate_pkt.clone(),
            token: valid_token.clone(),
            now_mono_ms: 1_031,
        })
        .expect("transport succeeds");
    match smuggled_approve {
        GateRpcResponse::ActionOutcome(Err(e)) => {
            assert!(
                e.contains("EPERM"),
                "expected EPERM for ApproveAndSubmit on agent.sock, got: {e}"
            );
        }
        other => panic!("expected EPERM ActionOutcome(Err), got {other:?}"),
    }

    // 6. ApproveSock lists pending challenge, executes once, and rejects replay!
    let pending_list = approve
        .list_pending_challenges()
        .expect("ListPendingChallenges on approve.sock");
    assert_eq!(pending_list.len(), 1);
    assert_eq!(pending_list[0].challenge_nonce, challenge.challenge_nonce);

    let approved_out = approve
        .approve_and_submit(sess, mutate_pkt.clone(), valid_token.clone(), 1_040)
        .expect("ApproveAndSubmit on approve.sock should succeed");
    let commit = match approved_out {
        GateOutcome::TxCommitted(r) => r,
        other => panic!("expected TxCommitted, got {other:?}"),
    };
    assert_eq!(
        fs::read(&target_file).unwrap(),
        b"saebyeok_phase5_healthy = false\n"
    );
    assert!(sandbox_dir.join("orphan_p5.tmp").exists());

    // Single-use replay on approve.sock MUST fail with EPERM!
    let replay_err = approve
        .approve_and_submit(sess, mutate_pkt, valid_token, 1_045)
        .expect_err("replayed HMAC token must be rejected");
    assert!(
        replay_err.contains("EPERM"),
        "expected EPERM on replay, got: {replay_err}"
    );

    // 7. EvaluateAndRollback over socket returns <240ms rollback + CRC32C-valid Layer 39 FailureEpisodeRecord!
    let telemetry = ActionOutcomeTelemetry {
        session_id: sess.into(),
        tx_id: commit.tx_id.clone(),
        snapshot_id: commit.snapshot_id.clone(),
        exit_code: 1,
        visual_prediction_err: 0.72,
        tau_vis_err: 0.35,
        logit_norm_entropy: 0.85,
        hippocampus_grounded_sim: 0.18,
        estimated_wal_restore_ms: 10.0,
        model_num_layers: 40,
        cluster_tag: 0x0055,
        hidden_post_norm: vec![0.8, 0.6, 0.0, 0.0],
        correction_dir: vec![0.0, 0.0, 1.0, 0.0],
    };
    let rb = agent
        .evaluate_and_rollback(
            commit.tx_id.clone(),
            commit.snapshot_id.clone(),
            sess,
            40,
            0x0055,
            telemetry,
            vec![0.8, 0.6, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        )
        .expect("EvaluateAndRollback over socket");
    assert!(rb.rolled_back);
    assert!(rb.within_240ms_sla);
    assert!(rb.rollback_elapsed_ms < ATOMIC_ROLLBACK_SLA_MS);
    assert_eq!(rb.preimage_sha256_verified, 1);
    assert_eq!(rb.orphan_tombstones, 0);
    assert_eq!(fs::read(&target_file).unwrap(), preimage);
    assert!(!sandbox_dir.join("orphan_p5.tmp").exists());

    let ep = rb
        .failure_episode
        .expect("CRC32C FailureEpisodeRecord expected");
    assert_eq!(ep.target_layer_idx, 39);
    assert_eq!(ep.model_num_layers, 40);
    assert_eq!(ep.cluster_tag, 0x0055);
    assert!(ep.verify_crc32c());

    // 8. InjectPhysicalEvdev: self-device ignored, physical USB human preempts <10ms
    let self_rec = approve
        .inject_physical_evdev(EvdevInputEvent::saebyeok_virtual_self(2_000, 120))
        .expect("inject self evdev");
    assert!(self_rec.is_virtual_self_event);
    assert!(!self_rec.preempted);

    let human_rec = approve
        .inject_physical_evdev(EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 2_050, 140))
        .expect("inject human evdev");
    assert!(!human_rec.is_virtual_self_event);
    assert!(human_rec.preempted);
    assert!(human_rec.within_10ms_sla);
    assert_eq!(human_rec.remaining_stuck_keys, 0);

    #[cfg(feature = "desktop-motor")]
    {
        // VirtWayland continues unaffected on seat_saebyeok with 0 seat0 opens!
        let virt_out = agent
            .submit_action(
                sess,
                ActionPacket::GuiMotorAct {
                    spec: GuiMotorSpec::virt_wayland(
                        DEFAULT_VIRT_WAYLAND_DISPLAY,
                        vec![BoundedGuiOp::PointerMove { x_px: 640, y_px: 360 }],
                    ),
                },
                None,
                2_100,
            )
            .expect("VirtWayland unaffected during SharedPrimary holdoff");
        match virt_out {
            GateOutcome::GuiMotorExecuted(r) => {
                assert!(!r.preempted);
                assert!(!r.seat0_uinput_accessed);
                assert!(!r.seat0_interference);
                assert_eq!(r.seat_id, VIRT_WAYLAND_SEAT_ID);
            }
            other => panic!("expected GuiMotorExecuted, got {other:?}"),
        }
    }
    #[cfg(not(feature = "desktop-motor"))]
    {
        let virt_err = agent
            .submit_action(
                sess,
                ActionPacket::GuiMotorAct {
                    spec: GuiMotorSpec::virt_wayland(
                        DEFAULT_VIRT_WAYLAND_DISPLAY,
                        vec![BoundedGuiOp::PointerMove { x_px: 640, y_px: 360 }],
                    ),
                },
                None,
                2_100,
            )
            .expect_err("headless build must reject GuiMotorAct over IPC");
        assert!(
            virt_err.contains("FEATURE_DISABLED: desktop-motor"),
            "expected FEATURE_DISABLED: desktop-motor, got: {virt_err}"
        );
    }

    // 9. Clean DaemonStop & socket cleanup
    approve.request_stop().expect("request_stop");
    let summary = server_handle
        .join()
        .expect("server thread panicked")
        .expect("server exited with error");
    assert!(summary.stopped_cleanly);
    assert!(summary.rejected_smuggling_attempts >= 3);
    assert_eq!(summary.rollbacks, 1);
    assert_eq!(summary.seat0_uinput_opens, 0);
    assert!(!agent_sock.exists());
    assert!(!approve_sock.exists());
}

#[test]
fn phase5_saebyeok_gated_serve_cli_clean_shutdown_and_sd_notify() {
    let bin = env!("CARGO_BIN_EXE_saebyeok-gated");
    let tmp = TempDirGuard::new("p5_gated_cli");
    let sock_dir = SocketDirGuard::new("dhg_cli");
    let sandbox_dir = tmp.path().join("sandbox");
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&sandbox_dir).unwrap();
    fs::create_dir_all(&state_dir).unwrap();

    let key = sha256(b"saebyeok-phase5-cli-serve-key-file");
    let key_file = tmp.path().join("operator.key");
    fs::write(&key_file, format!("{}\n", to_hex(&key))).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o600)).unwrap();
    }

    let run_dir = sock_dir.path().join("run");
    let agent_sock = run_dir.join("agent.sock");
    let approve_sock = run_dir.join("approve.sock");

    #[cfg(unix)]
    let notify_sock_path = sock_dir.path().join("notify.sock");
    #[cfg(unix)]
    let notify_receiver = {
        use std::os::unix::net::UnixDatagram;
        let rx = UnixDatagram::bind(&notify_sock_path).expect("bind test NOTIFY_SOCKET");
        rx.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        rx
    };

    let mut cmd = Command::new(bin);
    cmd.arg("--serve")
        .arg("--sandbox-root")
        .arg(&sandbox_dir)
        .arg("--state-root")
        .arg(&state_dir)
        .arg("--agent-sock")
        .arg(&agent_sock)
        .arg("--approve-sock")
        .arg(&approve_sock)
        .arg("--hmac-key-file")
        .arg(&key_file)
        .arg("--max-requests")
        .arg("8")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    #[cfg(unix)]
    cmd.env("NOTIFY_SOCKET", &notify_sock_path);

    let child = cmd.spawn().expect("spawn saebyeok-gated --serve");

    #[cfg(unix)]
    {
        let mut buf = [0u8; 128];
        let n = notify_receiver
            .recv(&mut buf)
            .expect("receive sd_notify READY=1");
        assert_eq!(&buf[..n], b"READY=1");
    }

    let (mut agent, mut approve) =
        wait_for_gate_clients(&agent_sock, &approve_sock, Duration::from_secs(5));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = fs::metadata(&run_dir).unwrap().permissions().mode() & 0o777;
        let agent_mode = fs::symlink_metadata(&agent_sock)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let approve_mode = fs::symlink_metadata(&approve_sock)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "socket dir must be 0700");
        assert_eq!(agent_mode, 0o600, "agent.sock must be 0600");
        assert_eq!(approve_mode, 0o600, "approve.sock must be 0600");
    }

    let st = agent.ping_status().expect("ping_status");
    assert!(st.contains("\"seat0_uinput_opens\":0"));

    approve.request_stop().expect("DaemonStop");

    #[cfg(unix)]
    {
        let mut buf = [0u8; 128];
        let n = notify_receiver
            .recv(&mut buf)
            .expect("receive sd_notify STOPPING=1");
        assert_eq!(&buf[..n], b"STOPPING=1");
    }

    let out = child.wait_with_output().expect("wait saebyeok-gated --serve");
    assert!(
        out.status.success(),
        "saebyeok-gated --serve exited non-zero: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_txt = String::from_utf8_lossy(&out.stdout);
    assert!(stdout_txt.contains("\"mode\":\"serve\""));
    assert!(stdout_txt.contains("\"stopped_cleanly\":true"));
    assert!(stdout_txt.contains("\"seat0_uinput_opens\":0"));
    assert!(!agent_sock.exists());
    assert!(!approve_sock.exists());
}

#[cfg(all(target_os = "linux", feature = "desktop-motor"))]
#[test]
fn phase5_linux_live_c11_daemon_helper_integration() {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};

    let bin = env!("CARGO_BIN_EXE_saebyeok-gated");
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let probe_src = workspace_root.join("probes").join("linux_motor_wayland_probe.c");

    let sock_dir = SocketDirGuard::new("dhg_hlp");
    let helper_bin = sock_dir.path().join("motor_helper");
    let compile_out = Command::new("gcc")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
        ])
        .arg(&helper_bin)
        .arg(&probe_src)
        .output()
        .expect("compile C11 --daemon-helper");
    assert!(
        compile_out.status.success(),
        "gcc failed: {}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let sandbox_dir = sock_dir.path().join("sandbox");
    let state_dir = sock_dir.path().join("state");
    let runtime_dir = sock_dir.path().join("xdg");
    let run_dir = sock_dir.path().join("run");
    let agent_sock = run_dir.join("agent.sock");
    let approve_sock = run_dir.join("approve.sock");
    let display_name = "saebyeok-virt-7";
    let expected_wayland_sock = runtime_dir.join(display_name);

    let key_hex = to_hex(&sha256(b"saebyeok-phase5-linux-helper-key"));
    let key_file = sock_dir.path().join("helper_operator.key");
    fs::write(&key_file, format!("{key_hex}\n")).unwrap();
    fs::set_permissions(&key_file, fs::Permissions::from_mode(0o600)).unwrap();

    let child = Command::new(bin)
        .arg("--serve")
        .arg("--sandbox-root")
        .arg(&sandbox_dir)
        .arg("--state-root")
        .arg(&state_dir)
        .arg("--agent-sock")
        .arg(&agent_sock)
        .arg("--approve-sock")
        .arg(&approve_sock)
        .arg("--helper-bin")
        .arg(&helper_bin)
        .arg("--runtime-dir")
        .arg(&runtime_dir)
        .arg("--wayland-display")
        .arg(display_name)
        .arg("--hmac-key-file")
        .arg(&key_file)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn saebyeok-gated --serve with live C11 helper");

    let (mut agent, mut approve) =
        wait_for_gate_clients(&agent_sock, &approve_sock, Duration::from_secs(5));

    // Verify virtual Wayland AF_UNIX socket exists with 0600 permissions
    let wl_meta = fs::symlink_metadata(&expected_wayland_sock)
        .expect("C11 helper must create virtual Wayland AF_UNIX socket");
    assert!(wl_meta.file_type().is_socket());
    assert_eq!(wl_meta.permissions().mode() & 0o777, 0o600);

    let st = agent.ping_status().expect("ping_status with live helper");
    assert!(st.contains("\"helper_active\":true"), "status={st}");
    assert!(st.contains("\"seat0_uinput_opens\":0"), "status={st}");
    assert!(st.contains(display_name), "status={st}");

    // Dispatch live VirtWayland GUI actuation through Rust gate -> C11 helper pipe
    let virt_out = agent
        .submit_action(
            "linux-helper-sess",
            ActionPacket::GuiMotorAct {
                spec: GuiMotorSpec::virt_wayland(
                    display_name,
                    vec![
                        BoundedGuiOp::PointerMove { x_px: 640, y_px: 360 },
                        BoundedGuiOp::ButtonClick {
                            button: 1,
                            x_px: 640,
                            y_px: 360,
                        },
                        BoundedGuiOp::ReleaseAll,
                    ],
                ),
            },
            None,
            5_000,
        )
        .expect("live VirtWayland GuiMotorAct");
    match virt_out {
        GateOutcome::GuiMotorExecuted(r) => {
            assert!(!r.preempted);
            assert!(!r.simulated);
            assert_eq!(r.ops_executed, 3);
            assert_eq!(r.ops_simulated, 0);
            assert_eq!(r.stuck_keys, 0);
            assert!(!r.seat0_uinput_accessed);
            assert!(!r.seat0_interference);
        }
        other => panic!("expected GuiMotorExecuted, got {other:?}"),
    }

    // Physical evdev preemption forwards RELEASE_ALL to live C11 helper cleanly
    let preempt = approve
        .inject_physical_evdev(EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 5_100, 120))
        .expect("inject physical evdev");
    assert!(preempt.preempted);
    assert!(preempt.within_10ms_sla);
    assert_eq!(preempt.remaining_stuck_keys, 0);

    approve.request_stop().expect("DaemonStop");
    let out = child.wait_with_output().expect("wait saebyeok-gated");
    assert!(
        out.status.success(),
        "saebyeok-gated failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_txt = String::from_utf8_lossy(&out.stdout);
    assert!(stdout_txt.contains("\"helper_active\":true"));
    assert!(stdout_txt.contains("\"stopped_cleanly\":true"));
    assert!(stdout_txt.contains("\"seat0_uinput_opens\":0"));

    // Verify ALL sockets (agent.sock, approve.sock, AND saebyeok-virt-7) were unlinked cleanly!
    assert!(!agent_sock.exists(), "agent.sock leaked");
    assert!(!approve_sock.exists(), "approve.sock leaked");
    assert!(
        !expected_wayland_sock.exists(),
        "C11 helper virtual Wayland socket leaked"
    );
}
