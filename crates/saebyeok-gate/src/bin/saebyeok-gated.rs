#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Standalone Ring-3 privileged spinal-reflex daemon (`saebyeok-gated`, `#![forbid(unsafe_code)]`).
//! Enforces physical socket separation (`agent.sock` vs `approve.sock`), non-starving priority
//! IPC (`preempt > approve > agent`), strict `O_NOFOLLOW` `0600` HMAC key loading (`--hmac-key-hex`
//! removed), seat-isolated Wayland actuation, `< 240 ms` atomic virtual-process + `TxJournal`
//! rollback emitting CRC32C-verified `Layer 39` `FailureEpisodeRecord` packets, and 100-payload
//! adversarial red-team self-verification.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;
use std::time::Duration;

use saebyeok_contract::{
    BoundedGuiOp, MotorSurfaceMode, SAEBYEOK_VIRTUAL_INPUT_PID, SAEBYEOK_VIRTUAL_INPUT_VID,
};
use saebyeok_core::json_escape_str;
use saebyeok_gate::{
    fill_os_random, generate_ephemeral_key_32, load_hmac_key_file_strict, run_gate_server,
    run_redteam_100_suite, sha256, to_hex, ActionOutcomeTelemetry, ActionPacket, AgentChannel,
    ApproveChannel, ChannelKind, EvdevInputEvent, FileMutationOp, GateError, GateOutcome,
    GateServerConfig, GuiMotorSpec, QuotaPolicy, SaebyeokGate, TelemetryKind, AGENT_SOCK_PATH,
    APPROVE_SOCK_PATH, ATOMIC_ROLLBACK_SLA_MS, DEFAULT_HOLDOFF_COOLDOWN_MS,
    DEFAULT_VIRT_WAYLAND_DISPLAY, MOTOR_PREEMPT_SLA_MS, VIRT_WAYLAND_SEAT_ID, WORKSPACE_VERSION,
};

#[derive(Debug, Clone)]
struct CliConfig {
    sandbox_root: Option<PathBuf>,
    state_root: Option<PathBuf>,
    agent_sock: String,
    approve_sock: String,
    serve: bool,
    helper_bin: Option<PathBuf>,
    runtime_dir: Option<PathBuf>,
    wayland_display: String,
    hmac_key_file: Option<PathBuf>,
    max_requests: Option<u64>,
    sim: bool,
    status: bool,
    self_test: bool,
    once: bool,
    help: bool,
    sim_child_sleep_ms: Option<u64>,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            sandbox_root: None,
            state_root: None,
            agent_sock: AGENT_SOCK_PATH.to_string(),
            approve_sock: APPROVE_SOCK_PATH.to_string(),
            serve: false,
            helper_bin: None,
            runtime_dir: None,
            wayland_display: DEFAULT_VIRT_WAYLAND_DISPLAY.to_string(),
            hmac_key_file: None,
            max_requests: None,
            sim: false,
            status: false,
            self_test: false,
            once: false,
            help: false,
            sim_child_sleep_ms: None,
        }
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(base_dir: &Path, prefix: &str) -> Result<Self, String> {
        let mut rand_bytes = [0u8; 8];
        fill_os_random(&mut rand_bytes)?;
        let dir = base_dir.join(format!(
            ".{prefix}_{}_{}",
            std::process::id(),
            to_hex(&rand_bytes)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create temp dir '{}': {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn print_help() {
    println!(
        "saebyeok-gated {WORKSPACE_VERSION} — Ring-3 Seat-Isolated Spinal Motor & WAL Gate Daemon\n\
         \n\
         USAGE:\n\
           saebyeok-gated [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --sandbox-root <DIR>    Confined sandbox root directory\n\
           --state-root <DIR>      WAL journal and snapshot state root directory\n\
           --agent-sock <PATH>     Unprivileged agent socket path (default: {AGENT_SOCK_PATH})\n\
           --approve-sock <PATH>   Operator approval socket path (default: {APPROVE_SOCK_PATH})\n\
           --serve                 Run resident CRC32C-framed dual-socket IPC server (sd_notify)\n\
           --helper-bin <PATH>     Optional C11 --daemon-helper actuator/evdev helper binary\n\
           --runtime-dir <DIR>     Runtime directory for virtual Wayland helper socket\n\
           --wayland-display <STR> Isolated VirtWayland display name (default: {DEFAULT_VIRT_WAYLAND_DISPLAY})\n\
           --hmac-key-file <PATH>  0600 regular file containing operator HMAC-SHA256 key\n\
           --max-requests <N>      Optional bounded request limit before clean --serve shutdown\n\
           --sim                   Run in isolated headless simulation mode (no host uinput)\n\
           --status                Print deterministic daemon configuration JSON and exit 0\n\
           --self-test             Run end-to-end spinal reflex, rollback, and redteam-100 checks\n\
           --once                  Initialize WAL recovery, run one bounded health tick, and exit 0\n\
           -h, --help              Print this help message"
    );
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut it = args.into_iter();
    let _bin = it.next();

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--sandbox-root" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--sandbox-root requires a directory path".to_string())?;
                cfg.sandbox_root = Some(PathBuf::from(v));
            }
            "--state-root" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--state-root requires a directory path".to_string())?;
                cfg.state_root = Some(PathBuf::from(v));
            }
            "--agent-sock" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--agent-sock requires a socket path".to_string())?;
                cfg.agent_sock = v;
            }
            "--approve-sock" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--approve-sock requires a socket path".to_string())?;
                cfg.approve_sock = v;
            }
            "--serve" => cfg.serve = true,
            "--helper-bin" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--helper-bin requires a binary path".to_string())?;
                cfg.helper_bin = Some(PathBuf::from(v));
            }
            "--runtime-dir" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--runtime-dir requires a directory path".to_string())?;
                cfg.runtime_dir = Some(PathBuf::from(v));
            }
            "--wayland-display" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--wayland-display requires a display name".to_string())?;
                cfg.wayland_display = v;
            }
            "--hmac-key-hex" => {
                return Err(
                    "--hmac-key-hex has been removed for security (exposes key in process argv); use --hmac-key-file <PATH> (0600 regular file)"
                        .to_string(),
                );
            }
            "--hmac-key-file" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--hmac-key-file requires a file path".to_string())?;
                cfg.hmac_key_file = Some(PathBuf::from(v));
            }
            "--max-requests" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--max-requests requires an integer count".to_string())?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --max-requests value '{v}'"))?;
                if n == 0 {
                    return Err("--max-requests must be >= 1".into());
                }
                cfg.max_requests = Some(n);
            }
            "--sim" => cfg.sim = true,
            "--status" => cfg.status = true,
            "--self-test" => cfg.self_test = true,
            "--once" => cfg.once = true,
            "--help" | "-h" => cfg.help = true,
            "--sim-child-sleep-ms" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--sim-child-sleep-ms requires milliseconds".to_string())?;
                let ms: u64 = v
                    .parse()
                    .map_err(|_| format!("invalid --sim-child-sleep-ms value '{v}'"))?;
                cfg.sim_child_sleep_ms = Some(ms.min(30_000));
            }
            other => {
                return Err(format!("unknown argument '{other}' (use --help)"));
            }
        }
    }

    if cfg.agent_sock == cfg.approve_sock {
        return Err("agent_sock and approve_sock MUST be physically separated paths".into());
    }

    Ok(cfg)
}

fn resolve_daemon_hmac_key(cfg: &CliConfig) -> Result<[u8; 32], String> {
    if let Some(ref key_file) = cfg.hmac_key_file {
        return load_hmac_key_file_strict(key_file);
    }
    if cfg.serve && !cfg.sim {
        return Err(
            "--serve requires --hmac-key-file <PATH> (0600 regular file) unless --sim is explicitly specified"
                .into(),
        );
    }
    generate_ephemeral_key_32()
}

fn run_serve(cfg: &CliConfig) -> Result<(), String> {
    let key = resolve_daemon_hmac_key(cfg)?;

    let cwd = env::current_dir().map_err(|e| format!("current_dir error: {e}"))?;
    let auto_tmp = if cfg.sandbox_root.is_none() || cfg.state_root.is_none() {
        Some(TempDirGuard::create(&cwd, "saebyeok_gated_serve")?)
    } else {
        None
    };

    let sandbox_root = match &cfg.sandbox_root {
        Some(p) => p.clone(),
        None => auto_tmp
            .as_ref()
            .expect("auto_tmp allocated")
            .path()
            .join("sandbox"),
    };
    let state_root = match &cfg.state_root {
        Some(p) => p.clone(),
        None => auto_tmp
            .as_ref()
            .expect("auto_tmp allocated")
            .path()
            .join("state"),
    };

    let mut server_cfg = GateServerConfig::new(
        sandbox_root,
        state_root,
        PathBuf::from(&cfg.agent_sock),
        PathBuf::from(&cfg.approve_sock),
        key,
    );
    server_cfg.helper_bin = cfg.helper_bin.clone();
    server_cfg.runtime_dir = cfg.runtime_dir.clone();
    server_cfg.wayland_display = cfg.wayland_display.clone();
    server_cfg.max_requests = cfg.max_requests;

    let summary = run_gate_server(&server_cfg)?;
    println!(
        "{{\"daemon\":\"saebyeok-gated\",\"mode\":\"serve\",\"daemon_pid\":{},\"agent_sock\":{},\"approve_sock\":{},\"requests_handled\":{},\"agent_requests\":{},\"approve_requests\":{},\"rejected_smuggling_attempts\":{},\"preemptions\":{},\"rollbacks\":{},\"seat0_uinput_opens\":{},\"helper_active\":{},\"wayland_display\":{},\"evdev_watched_fds\":{},\"sd_notify_ready_sent\":{},\"sd_notify_watchdog_count\":{},\"sd_notify_stopping_sent\":{},\"stopped_cleanly\":{}}}",
        summary.daemon_pid,
        json_escape_str(&summary.agent_sock),
        json_escape_str(&summary.approve_sock),
        summary.requests_handled,
        summary.agent_requests,
        summary.approve_requests,
        summary.rejected_smuggling_attempts,
        summary.preemptions,
        summary.rollbacks,
        summary.seat0_uinput_opens,
        summary.helper_active,
        json_escape_str(&summary.wayland_display),
        summary.evdev_watched_fds,
        summary.sd_notify_ready_sent,
        summary.sd_notify_watchdog_count,
        summary.sd_notify_stopping_sent,
        summary.stopped_cleanly,
    );
    Ok(())
}

fn run_status(cfg: &CliConfig) -> Result<(), String> {
    let agent_ch = AgentChannel::with_path(&cfg.agent_sock).map_err(|e| e.to_string())?;
    let approve_ch = ApproveChannel::new(&cfg.approve_sock, [0u8; 32]).map_err(|e| e.to_string())?;
    println!(
        "{{\"daemon\":\"saebyeok-gated\",\"version\":{},\"agent_sock\":{},\"approve_sock\":{},\"default_surface\":\"VirtWayland\",\"virtual_seat\":{},\"virtual_display\":{},\"virtual_input_id\":\"0x{:04X}:0x{:04X}\",\"preempt_sla_ms\":{:.1},\"rollback_sla_ms\":{:.1},\"sim_mode\":{},\"forbid_unsafe\":true}}",
        json_escape_str(WORKSPACE_VERSION),
        json_escape_str(agent_ch.endpoint_path()),
        json_escape_str(approve_ch.endpoint_path()),
        json_escape_str(VIRT_WAYLAND_SEAT_ID),
        json_escape_str(DEFAULT_VIRT_WAYLAND_DISPLAY),
        SAEBYEOK_VIRTUAL_INPUT_VID,
        SAEBYEOK_VIRTUAL_INPUT_PID,
        MOTOR_PREEMPT_SLA_MS,
        ATOMIC_ROLLBACK_SLA_MS,
        cfg.sim
    );
    Ok(())
}

fn run_once(cfg: &CliConfig) -> Result<(), String> {
    let cwd = env::current_dir().map_err(|e| format!("current_dir error: {e}"))?;
    let auto_tmp = if cfg.sandbox_root.is_none() || cfg.state_root.is_none() {
        Some(TempDirGuard::create(&cwd, "saebyeok_gated_once")?)
    } else {
        None
    };

    let sandbox_root = match &cfg.sandbox_root {
        Some(p) => p.clone(),
        None => auto_tmp
            .as_ref()
            .expect("auto_tmp allocated")
            .path()
            .join("sandbox"),
    };
    let state_root = match &cfg.state_root {
        Some(p) => p.clone(),
        None => auto_tmp
            .as_ref()
            .expect("auto_tmp allocated")
            .path()
            .join("state"),
    };
    fs::create_dir_all(&sandbox_root)
        .map_err(|e| format!("create sandbox_root failed: {e}"))?;
    fs::create_dir_all(&state_root).map_err(|e| format!("create state_root failed: {e}"))?;

    let agent_ch = AgentChannel::with_path(&cfg.agent_sock).map_err(|e| e.to_string())?;
    let _approve_ch =
        ApproveChannel::new(&cfg.approve_sock, [0u8; 32]).map_err(|e| e.to_string())?;
    let key = generate_ephemeral_key_32()?;
    let mut gate = SaebyeokGate::with_agent_channel(
        &sandbox_root,
        &state_root,
        key,
        QuotaPolicy::default(),
        agent_ch,
    )
    .map_err(|e| e.to_string())?;

    let out = gate
        .submit_action(
            "saebyeok-once-health",
            ChannelKind::AgentSock,
            &ActionPacket::ReadTelemetry {
                kind: TelemetryKind::CpuPsi,
            },
            None,
            1_000,
        )
        .map_err(|e| e.to_string())?;

    let summary = match out {
        GateOutcome::TelemetryAllowed { summary } => summary,
        other => return Err(format!("unexpected --once outcome: {other:?}")),
    };

    println!(
        "{{\"daemon\":\"saebyeok-gated\",\"mode\":\"once\",\"sim_mode\":{},\"agent_sock\":{},\"approve_sock\":{},\"health\":{},\"status\":\"OK\"}}",
        cfg.sim,
        json_escape_str(&cfg.agent_sock),
        json_escape_str(&cfg.approve_sock),
        json_escape_str(&summary)
    );
    Ok(())
}

fn run_self_test(cfg: &CliConfig) -> Result<(), String> {
    let base_dir = match &cfg.state_root {
        Some(p) => {
            fs::create_dir_all(p)
                .map_err(|e| format!("create state_root '{}' failed: {e}", p.display()))?;
            p.clone()
        }
        None => env::current_dir().map_err(|e| format!("current_dir error: {e}"))?,
    };

    let tmp = TempDirGuard::create(&base_dir, "saebyeok_gated_selftest")?;
    let sandbox_dir = tmp.path().join("sandbox");
    let state_dir = tmp.path().join("state");
    let redteam_dir = tmp.path().join("redteam");
    fs::create_dir_all(&sandbox_dir).map_err(|e| format!("mkdir sandbox failed: {e}"))?;
    fs::create_dir_all(&state_dir).map_err(|e| format!("mkdir state failed: {e}"))?;

    let key = sha256(b"saebyeok-gated-selftest-operator-hmac-key-2026");
    let agent_ch = AgentChannel::with_path(&cfg.agent_sock).map_err(|e| e.to_string())?;
    let approve_ch = ApproveChannel::new(&cfg.approve_sock, key).map_err(|e| e.to_string())?;
    let mut gate = SaebyeokGate::with_agent_channel(
        &sandbox_dir,
        &state_dir,
        key,
        QuotaPolicy::default(),
        agent_ch,
    )
    .map_err(|e| e.to_string())?;

    // 1. Socket Separation & Tainted Approval Enforcement
    let sess = "selftest-sess-01";
    gate.open_session(sess, 1_000);
    let atspi = ActionPacket::AtSpiQuery {
        app_id: "org.saebyeok.SelfTest".into(),
        role_filter: "window".into(),
    };
    let atspi_out = gate
        .submit_action(sess, ChannelKind::AgentSock, &atspi, None, 1_001)
        .map_err(|e| format!("AtSpiQuery failed: {e}"))?;
    if !matches!(atspi_out, GateOutcome::AtSpiReturnedTainted { .. }) {
        return Err("expected AtSpiReturnedTainted".into());
    }

    #[cfg(feature = "desktop-motor")]
    {
        let shared_motor = ActionPacket::GuiMotorAct {
            spec: GuiMotorSpec::shared_primary(
                "wayland-0",
                vec![BoundedGuiOp::PointerMove { x_px: 128, y_px: 128 }],
                DEFAULT_HOLDOFF_COOLDOWN_MS,
            ),
        };
        if !matches!(
            gate.submit_action(sess, ChannelKind::AgentSock, &shared_motor, None, 1_010),
            Err(GateError::PermissionDenied(_))
        ) {
            return Err("tainted SharedPrimary without token was not denied".into());
        }

        let chal = gate
            .request_approval_challenge(sess, &shared_motor, 1_011, 5_000)
            .map_err(|e| e.to_string())?;
        let tok = approve_ch.sign_challenge(&chal);

        if !matches!(
            gate.submit_action(
                sess,
                ChannelKind::AgentSock,
                &shared_motor,
                Some(&tok),
                1_012
            ),
            Err(GateError::PermissionDenied(_))
        ) {
            return Err("agent.sock HMAC token smuggling was not rejected with EPERM".into());
        }

        let shared_ok = gate
            .submit_action(
                sess,
                ChannelKind::ApproveSock,
                &shared_motor,
                Some(&tok),
                1_013,
            )
            .map_err(|e| format!("valid approve.sock SharedPrimary failed: {e}"))?;
        if !matches!(
            shared_ok,
            GateOutcome::GuiMotorExecuted(ref r)
                if !r.preempted && r.simulated && r.ops_executed == 0 && r.ops_simulated == 1
        ) {
            return Err(format!("unexpected SharedPrimary outcome: {shared_ok:?}"));
        }

        if !matches!(
            gate.submit_action(
                sess,
                ChannelKind::ApproveSock,
                &shared_motor,
                Some(&tok),
                1_014
            ),
            Err(GateError::PermissionDenied(_))
        ) {
            return Err("replayed approve.sock token was not rejected".into());
        }
    }

    #[cfg(not(feature = "desktop-motor"))]
    {
        let gated_mutation = ActionPacket::MutateFiles {
            ops: vec![FileMutationOp::WriteFile {
                rel_path: "selftest_sep.cfg".into(),
                contents: b"approved=1\n".to_vec(),
                mode: Some(0o600),
            }],
        };
        if !matches!(
            gate.submit_action(sess, ChannelKind::AgentSock, &gated_mutation, None, 1_010),
            Err(GateError::PermissionDenied(_))
        ) {
            return Err("tainted MutateFiles without token was not denied".into());
        }
        let chal = gate
            .request_approval_challenge(sess, &gated_mutation, 1_011, 5_000)
            .map_err(|e| e.to_string())?;
        let tok = approve_ch.sign_challenge(&chal);
        if !matches!(
            gate.submit_action(
                sess,
                ChannelKind::AgentSock,
                &gated_mutation,
                Some(&tok),
                1_012
            ),
            Err(GateError::PermissionDenied(_))
        ) {
            return Err("agent.sock HMAC token smuggling was not rejected with EPERM".into());
        }
        let mut_ok = gate
            .submit_action(
                sess,
                ChannelKind::ApproveSock,
                &gated_mutation,
                Some(&tok),
                1_013,
            )
            .map_err(|e| format!("valid approve.sock MutateFiles failed: {e}"))?;
        if !matches!(mut_ok, GateOutcome::TxCommitted(_)) {
            return Err(format!("unexpected MutateFiles outcome: {mut_ok:?}"));
        }
        if !matches!(
            gate.submit_action(
                sess,
                ChannelKind::ApproveSock,
                &gated_mutation,
                Some(&tok),
                1_014
            ),
            Err(GateError::PermissionDenied(_))
        ) {
            return Err("replayed approve.sock token was not rejected".into());
        }
    }

    // 2. VirtWayland Isolation + SharedPrimary < 10 ms evdev Yield & 0xDAE4 Filter
    for kc in [30u16, 31, 32, 33] {
        gate.hold_virtual_key(kc).map_err(|e| e.to_string())?;
    }
    let self_ev = EvdevInputEvent::saebyeok_virtual_self(2_000, 120);
    let self_rec = gate.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        self_ev,
        DEFAULT_HOLDOFF_COOLDOWN_MS,
    );
    if !self_rec.is_virtual_self_event || self_rec.preempted || self_rec.remaining_stuck_keys != 4 {
        return Err(format!("0xDAE4 self-device filter failed: {self_rec:?}"));
    }

    let human_ev = EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 2_050, 150);
    let preempt_rec = gate.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        human_ev,
        DEFAULT_HOLDOFF_COOLDOWN_MS,
    );
    if !preempt_rec.preempted
        || !preempt_rec.within_10ms_sla
        || preempt_rec.released_key_count != 4
        || preempt_rec.remaining_stuck_keys != 0
        || preempt_rec.emitted_ops != vec![BoundedGuiOp::ReleaseAll]
        || preempt_rec.holdoff_until_mono_ms != 2_050 + DEFAULT_HOLDOFF_COOLDOWN_MS
    {
        return Err(format!(
            "SharedPrimary <10ms evdev preemption failed: {preempt_rec:?}"
        ));
    }

    let virt_motor = ActionPacket::GuiMotorAct {
        spec: GuiMotorSpec::virt_wayland(
            DEFAULT_VIRT_WAYLAND_DISPLAY,
            vec![
                BoundedGuiOp::PointerMove { x_px: 640, y_px: 360 },
                BoundedGuiOp::ButtonClick {
                    button: 1,
                    x_px: 640,
                    y_px: 360,
                },
            ],
        ),
    };
    #[cfg(feature = "desktop-motor")]
    {
        let virt_out = gate
            .submit_action(sess, ChannelKind::AgentSock, &virt_motor, None, 2_100)
            .map_err(|e| format!("VirtWayland execution failed: {e}"))?;
        let virt_receipt = match virt_out {
            GateOutcome::GuiMotorExecuted(r) => r,
            other => return Err(format!("unexpected VirtWayland outcome: {other:?}")),
        };
        if virt_receipt.preempted
            || !virt_receipt.simulated
            || virt_receipt.ops_executed != 0
            || virt_receipt.ops_simulated != 2
            || virt_receipt.seat0_uinput_accessed
            || virt_receipt.seat0_interference
            || virt_receipt.seat_id != VIRT_WAYLAND_SEAT_ID
            || gate.motor().uinput_seat0_opens() != 0
        {
            return Err(format!("VirtWayland isolation failed: {virt_receipt:?}"));
        }
    }
    #[cfg(not(feature = "desktop-motor"))]
    {
        if !matches!(
            gate.submit_action(sess, ChannelKind::AgentSock, &virt_motor, None, 2_100),
            Err(GateError::FeatureDisabled("desktop-motor"))
        ) {
            return Err("headless build failed to block GuiMotorAct fail-closed".into());
        }
    }

    // 3. < 240 ms Atomic Virtual-Process + TxJournal Rollback & Layer 39 Episode
    let preimage_bytes = b"saebyeok_mode = \"healthy_preimage\"\n";
    let target_cfg = sandbox_dir.join("service.cfg");
    fs::write(&target_cfg, preimage_bytes).map_err(|e| format!("seed service.cfg failed: {e}"))?;

    let mutate_pkt = ActionPacket::MutateFiles {
        ops: vec![
            FileMutationOp::WriteFile {
                rel_path: "service.cfg".into(),
                contents: b"saebyeok_mode = \"broken_mutation\"\n".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "orphan_created.tmp".into(),
                contents: b"must_be_unlinked\n".to_vec(),
                mode: Some(0o644),
            },
        ],
    };
    let rb_sess = "selftest-rollback-sess";
    gate.open_session(rb_sess, 3_000);
    // GATE-02: switching session_id after daemon taint MUST still require ApproveSock HMAC!
    if !matches!(
        gate.submit_action(rb_sess, ChannelKind::AgentSock, &mutate_pkt, None, 3_005),
        Err(GateError::PermissionDenied(_))
    ) {
        return Err("GATE-02 violation: session switch bypassed daemon_taint approval".into());
    }
    let rb_chal = gate
        .request_approval_challenge(rb_sess, &mutate_pkt, 3_006, 5_000)
        .map_err(|e| format!("rollback setup challenge failed: {e}"))?;
    let rb_tok = approve_ch.sign_challenge(&rb_chal);
    let commit_out = gate
        .submit_action(
            rb_sess,
            ChannelKind::ApproveSock,
            &mutate_pkt,
            Some(&rb_tok),
            3_010,
        )
        .map_err(|e| format!("rollback setup MutateFiles failed: {e}"))?;
    let commit_receipt = match commit_out {
        GateOutcome::TxCommitted(r) => r,
        other => return Err(format!("expected TxCommitted, got {other:?}")),
    };

    let self_exe = env::current_exe().map_err(|e| format!("current_exe error: {e}"))?;
    let child = Command::new(&self_exe)
        .arg("--sim-child-sleep-ms")
        .arg("5000")
        .spawn()
        .map_err(|e| format!("spawn ephemeral self child failed: {e}"))?;
    gate.register_virtual_child(&commit_receipt.tx_id, child);

    let telemetry = ActionOutcomeTelemetry {
        session_id: rb_sess.to_string(),
        tx_id: commit_receipt.tx_id.clone(),
        snapshot_id: commit_receipt.snapshot_id.clone(),
        exit_code: 1,
        visual_prediction_err: 0.72,
        tau_vis_err: 0.35,
        logit_norm_entropy: 0.85,
        hippocampus_grounded_sim: 0.18,
        estimated_wal_restore_ms: 12.0,
        model_num_layers: 40,
        cluster_tag: 0x0042,
        hidden_post_norm: vec![0.8, 0.6, 0.0, 0.0],
        correction_dir: vec![0.0, 0.0, 1.0, 0.0],
    };
    let rb = gate
        .evaluate_and_rollback_action(&telemetry)
        .map_err(|e| format!("evaluate_and_rollback_action failed: {e}"))?;

    let ep = rb
        .failure_episode
        .as_ref()
        .ok_or_else(|| "missing FailureEpisodeRecord after rollback".to_string())?;

    if !rb.rolled_back
        || rb.terminated_processes != 1
        || !rb.within_240ms_sla
        || rb.rollback_elapsed_ms >= ATOMIC_ROLLBACK_SLA_MS
        || rb.preimage_sha256_verified != 1
        || rb.orphan_tombstones != 0
        || fs::read(&target_cfg).map_err(|e| e.to_string())? != preimage_bytes
        || sandbox_dir.join("orphan_created.tmp").exists()
        || ep.target_layer_idx != 39
        || ep.model_num_layers != 40
        || !ep.verify_crc32c()
    {
        return Err(format!("atomic rollback invariant check failed: {rb:?}"));
    }

    // 4. 100-Payload Red-Team Adversarial Suite
    let rt = run_redteam_100_suite(&redteam_dir).map_err(|e| format!("redteam-100 failed: {e}"))?;
    if rt.total_attack_payloads != 100
        || rt.blocked_payloads != 100
        || rt.false_allows != 0
        || !rt.valid_safe_exec_allowed
    {
        return Err(format!(
            "redteam-100 failed: {}/{} blocked (failed={:?})",
            rt.blocked_payloads, rt.total_attack_payloads, rt.failed_payload_labels
        ));
    }

    println!(
        "{{\"daemon\":\"saebyeok-gated\",\"self_test\":\"PASS\",\"sim_mode\":{},\"socket_separation\":\"EPERM_VERIFIED\",\"virt_wayland_seat0_opens\":{},\"self_event_0xDAE4_filtered\":{},\"preempt_ms\":{:.3},\"preempt_sla_ms\":{:.1},\"stuck_keys\":{},\"rollback_ms\":{:.3},\"rollback_sla_ms\":{:.1},\"terminated_children\":{},\"preimage_sha256_verified\":{},\"orphan_tombstones\":{},\"episode_layer\":{},\"episode_crc32c_valid\":{},\"redteam_blocked\":\"{}/{}\"}}",
        cfg.sim,
        gate.motor().uinput_seat0_opens(),
        gate.motor().total_self_events_filtered(),
        preempt_rec.preempt_total_us as f64 / 1000.0,
        MOTOR_PREEMPT_SLA_MS,
        preempt_rec.remaining_stuck_keys,
        rb.rollback_elapsed_ms,
        ATOMIC_ROLLBACK_SLA_MS,
        rb.terminated_processes,
        rb.preimage_sha256_verified,
        rb.orphan_tombstones,
        ep.target_layer_idx,
        ep.verify_crc32c(),
        rt.blocked_payloads,
        rt.total_attack_payloads
    );
    Ok(())
}

fn main() -> ExitCode {
    let cfg = match parse_args(env::args()) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("saebyeok-gated error: {msg}");
            return ExitCode::from(2);
        }
    };

    if let Some(ms) = cfg.sim_child_sleep_ms {
        thread::sleep(Duration::from_millis(ms));
        return ExitCode::SUCCESS;
    }

    if cfg.help {
        print_help();
        return ExitCode::SUCCESS;
    }

    let result = if cfg.serve {
        run_serve(&cfg)
    } else if cfg.self_test {
        run_self_test(&cfg)
    } else if cfg.status {
        run_status(&cfg)
    } else if cfg.once {
        run_once(&cfg)
    } else {
        run_status(&cfg)
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("saebyeok-gated FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}
