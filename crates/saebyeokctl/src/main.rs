#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Operator CLI, native Orca `ACP v1` stdio agent, and H3/H4/H5 empirical harness runner
//! (`saebyeokctl` — `대한-새벽 (DAEHAN-SAEBYEOK)`).

use saebyeokctl::{
    acp_cmd, agent_connect, e3_verify, eval, http_gateway_util, mcp_server, model_pin,
    openai_server, openai_wire, vlm,
};

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use saebyeok_contract::{
    dhsleep1_bank_byte_geometry, encode_q16, validate_sleep_bank_image, BoundedGuiOp,
    DeltaNetFooterSummary, GpuPowerState, IpcControlOp, IpcControlPacket, IpcLargePromptPayload,
    IpcPromptPacket, IpcResponsePacket, ModelTopologySpec, MotorSurfaceMode, SuperSlabHeader,
    DEFAULT_SLEEP_MICRO_RANK, DELTANET_FOOTER_SIZE, LINUX_BUS_VIRTUAL, MAX_SLEEP_MICRO_EXPERTS,
    SAEBYEOK_SLAB_ABI_VERSION, SAEBYEOK_SLAB_MAGIC, SAEBYEOK_VIRTUAL_INPUT_PID,
    SAEBYEOK_VIRTUAL_INPUT_VID, SUPERSLAB_HEADER_SIZE,
};
use saebyeok_core::{
    distill_sleep_micro_expert_slot_i8, evaluate_metacognitive_rollback,
    evaluate_motor_reflex_step, is_saebyeok_virtual_self_device, json_escape_str,
};
use saebyeok_cortex_gpu::{
    open_hot_cortex_from_header, validate_micro_expert_placement, CortexBackendKind, HotCortexPort,
    KernelArg, KernelLaunchSpec, SimHotCortex, DEFAULT_PIPELINE_LAYERS,
};
use saebyeok_gate::{
    hmac_sha256, load_hmac_key_file_strict, parse_safe_exec_request, sha256, to_hex, ActionPacket,
    ApproveChannel, FileMutationOp, GateError, GateOutcome, GateSocketClient, GuiMotorSpec,
    QuotaPolicy, SimulatedCrashPoint, TxJournal, AGENT_SOCK_PATH, APPROVE_SOCK_PATH,
    DEFAULT_HOLDOFF_COOLDOWN_MS, DEFAULT_MAX_PINNED_SNAPSHOTS, DEFAULT_MAX_SNAPSHOTS,
};
#[cfg(feature = "desktop-motor")]
use saebyeok_gate::{EvdevInputEvent, DEFAULT_VIRT_WAYLAND_DISPLAY};
use saebyeok_slab::{
    convert_safetensors_to_saebyeok, convert_safetensors_vision_to_saebyeok,
    emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
    emit_synthetic_dense_hf_fixture, emit_synthetic_qwen4_hf_fixture, import_huggingface_model,
    resolve_model_file, serialize_dhsleep1_generation, SimdLutBackend, SleepBankAbFile,
    UniversalImportOptions, DEFAULT_HOT_FILENAME, DEFAULT_SLAB_FILENAME,
    DEFAULT_SLEEP_BANK_FILENAME, LEGACY_HOT_FILENAME, LEGACY_SLAB_FILENAME,
    LEGACY_SLEEP_BANK_FILENAME,
};
use saebyeokctl::external_openai::DaemonBackendMode;
use saebyeokd::{
    discover_hippocampus_device, load_rgb_image_file, read_live_linux_psi,
    send_control_over_shared_ipc, send_large_prompt_over_shared_ipc, send_prompt_over_shared_ipc,
    serve_ipc_ring_turn, submit_prompt_over_ipc_ring, validate_dual_daemon_oom_priority,
    validate_production_ring_path, validate_raw_hippocampus_device_path, AdaptiveLookaheadPolicy,
    ClosedLoopSleepCoordinator, HeterogeneousInferenceEngine, InferenceTurnReport, IpcRing,
    IpcSlotHeader, SharedSensoryRing, SystemdServiceContract, VolatileSensoryRing,
    DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME, DEFAULT_IPC_RING_PATH, DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL,
    DEFAULT_SENSORY_FRAME_CAPACITY, ROLLBACK_SLA_MS, SUBMIT_DEADLINE_NS,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let result = match args[0].as_str() {
        "--version" | "-V" | "version" => {
            println!("{}", acp_cmd::ACP_CLI_VERSION_BANNER);
            Ok(())
        }
        "acp" => acp_cmd::cmd_acp(&args[1..]),
        "models" => cmd_models(&args[1..]),
        "status" => cmd_status(),
        "doctor" => cmd_doctor(&args[1..]),
        "sensory-off" => cmd_sensory_off(&args[1..]),
        "daemon-ping" => cmd_daemon_ping(&args[1..]),
        "daemon-stop" => cmd_daemon_stop(&args[1..]),
        "model-swap" => cmd_model_swap(&args[1..]),
        "model-unload" => cmd_model_unload(&args[1..]),
        "reclaim-memory" => cmd_reclaim_memory(&args[1..]),
        "tx-demo" => cmd_tx_demo(),
        "eval-suite" => cmd_eval_suite(&args[1..]),
        "e3-verify" => e3_verify::cmd_e3_verify(&args[1..]),
        "convert-checkpoint" => cmd_convert_checkpoint(&args[1..]),
        "convert-vision" => cmd_convert_vision(&args[1..]),
        "import" => cmd_import(&args[1..]),
        "serve-openai" => cmd_serve_openai(&args[1..]),
        "token" => cmd_token(&args[1..]),
        "mcp-serve" => mcp_server::cmd_mcp_serve(&args[1..]),
        "connect" => agent_connect::cmd_connect(&args[1..]),
        "infer" => cmd_infer(&args[1..]),
        "chat" => cmd_chat(&args[1..]),
        "gate-status" => cmd_gate_status(&args[1..]),
        "gate-approve" => cmd_gate_approve(&args[1..]),
        "motor-act" => cmd_motor_act(&args[1..]),
        "sleep-distill" => cmd_sleep_distill(&args[1..]),
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("saebyeokctl error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!(
        "{} — {} (contract v{})\n\
         Usage:\n  \
           saebyeokctl --version\n  \
           saebyeokctl acp [--endpoint http://127.0.0.1:18080] [--token-file <0600 PATH>] [--model daehan-saebyeok]\n  \
           saebyeokctl connect <orca|antigravity|claude-code|codex|opencode2|herdr|all> [--dry-run | --apply] [--endpoint http://127.0.0.1:18080] [--model daehan-saebyeok] [--saebyeokctl-bin <PATH>] [--orca-config <PATH>]\n  \
           saebyeokctl models pin --id <ID> --model-dir <DIR> [--manifest <FILE>] [--out <TOML_PATH>]\n  \
           saebyeokctl token <issue|list|revoke|purge> --store <PATH> [...]\n  \
           saebyeokctl status\n  \
           saebyeokctl doctor [--dry-run | --self-test | --live]\n  \
           saebyeokctl sensory-off [--ipc-ring <PATH>] [--sensory-ring <PATH>] [--sim]\n  \
           saebyeokctl daemon-ping [--ipc-ring <PATH>]\n  \
           saebyeokctl daemon-stop [--ipc-ring <PATH>]\n  \
           saebyeokctl model-swap --ipc-ring <PATH> --model-dir <DIR>\n  \
           saebyeokctl model-unload --ipc-ring <PATH>\n  \
           saebyeokctl reclaim-memory --ipc-ring <PATH>\n  \
           saebyeokctl tx-demo\n  \
           saebyeokctl eval-suite --seeds <N> --out-dir <DIR>\n  \
           saebyeokctl e3-verify [--sim] [--verify-raw-roundtrip] [--json-out <FILE>]\n  \
           saebyeokctl convert-checkpoint [--safetensors-dir <DIR> | --emit-fixture-4l <DIR>] --out-dir <DIR> [--hot-ratio <FLOAT>]\n  \
           saebyeokctl convert-vision [--safetensors-dir <DIR> | --emit-fixture-vis <DIR>] --out-dir <DIR>\n  \
           saebyeokctl import --input <HF_DIR> --output <OUT_DIR> [--hot-ratio <FLOAT>] [--ple-quant nf4|i8] [--emit-fixture-dense-llama <DIR> | --emit-fixture-dense-gemma <DIR> | --emit-fixture-qwen4 <DIR>]\n  \
           saebyeokctl serve-openai [--bind 127.0.0.1:18080] [--model-dir <DIR> | --ipc-ring <PATH> | --backend openai --openai-endpoint <URL> --openai-model <NAME>] [--token-store <PATH>] [--models-toml <PATH>] [--sensory-ring <PATH>] [--ros2-state <PATH>] [--queue-timeout <SECS>] [--gate-sock <PATH>] [--hmac-key-file <PATH>] [--sim] [--max-seq-len <N>] [--max-requests <N>]\n  \
           saebyeokctl mcp-serve [--bridge-url http://127.0.0.1:18080] [--token-file <0600 PATH>]\n  \
           saebyeokctl infer [--model-dir <DIR> | --ipc-ring <PATH>] --prompt \"<TEXT>\" [--image <PATH>] [--use-sensory-ring] [--max-tokens <N>] [--temp <FLOAT>] [--sim] [--tainted] [--json-out <FILE>]\n  \
           saebyeokctl chat [--model-dir <DIR> | --ipc-ring <PATH>] --prompt \"<TEXT>\" [--image <PATH>] [--use-sensory-ring] [--max-tokens <N>] [--sim] [--tainted]\n  \
           saebyeokctl gate-status [--gate-sock <PATH>] [--ipc-ring <PATH>] [--sim] [--json-out <FILE>]\n  \
           saebyeokctl gate-approve --approve-sock <PATH> --hmac-key-file <0600 PATH> [--list | --nonce <32HEX> --session <ID> [--action-cmd \"<SAFE_CMD>\"]] [--json-out <FILE>]\n  \
           saebyeokctl motor-act --surface <virt-wayland|shared-primary> --op <release-all|pointer-move|button-click|key-tap> [--gate-sock <PATH>] [--approve-sock <PATH>] [--inject-evdev] [--wayland-display <STR>] [--session <ID>] [--x <U16>] [--y <U16>] [--button <U8>] [--keycode <U16>] [--human-evdev-ms <F64>] [--virtual-self] [--sim] [--json-out <FILE>]\n  \
           saebyeokctl sleep-distill [--model-dir <DIR>] [--ipc-ring <PATH>] [--sim] [--json-out <FILE>]",
        openai_wire::BRAND_DISPLAY_NAME,
        acp_cmd::ACP_CLI_VERSION_BANNER,
        saebyeok_contract::WORKSPACE_VERSION
    );
}

fn cmd_status() -> Result<(), String> {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let saebyeokd_unit = SystemdServiceContract::saebyeokd_contract();
    let gated_unit = SystemdServiceContract::saebyeok_gated_contract();

    println!(
        "SAEBYEOK (새벽) Operator Status — v{} (contract v{})",
        saebyeok_core::WORKSPACE_VERSION,
        saebyeok_contract::WORKSPACE_VERSION
    );
    println!("  architecture       : Option A Dual-Daemon (saebyeokd + saebyeok-gated)");
    println!("  host_os            : {} / {}", env::consts::OS, env::consts::ARCH);
    println!("  logical_cpus       : {cpus}");
    println!("  ipc_ring_path      : {DEFAULT_IPC_RING_PATH} (0750, slot=64B, deadline={}ms)", SUBMIT_DEADLINE_NS / 1_000_000);
    println!("  gate_agent_sock    : {AGENT_SOCK_PATH} (0700 saebyeokd)");
    println!("  gate_approve_sock  : {APPROVE_SOCK_PATH} (0700 operator)");
    println!(
        "  snapshot_ring_cap  : max={} (pinned<={}), enospc_floor=10% bytes/inodes",
        DEFAULT_MAX_SNAPSHOTS, DEFAULT_MAX_PINNED_SNAPSHOTS
    );
    println!(
        "  oom_score_adjust   : saebyeokd={} vs saebyeok-gated={}",
        saebyeokd_unit.oom_score_adjust, gated_unit.oom_score_adjust
    );
    println!("  storage_ladder     : Btrfs -> ZFS -> OverlayFS -> AtomicCowDir");
    match read_live_linux_psi() {
        Some((cpu, mem)) => {
            println!(
                "  linux_psi_live     : cpu.total={}us (avg10={:.2}) mem.total={}us (avg10={:.2})",
                cpu.some_total_us, cpu.some_avg10, mem.some_total_us, mem.some_avg10
            );
        }
        None => {
            println!("  linux_psi_live     : unavailable on host OS (use WSL2/Ubuntu 24.04 probe)");
        }
    }
    Ok(())
}

fn cmd_doctor(args: &[String]) -> Result<(), String> {
    let self_test = args.iter().any(|a| a == "--dry-run" || a == "--self-test");
    let require_live = args.iter().any(|a| a == "--live");
    println!(
        "saebyeokctl doctor (mode={}) — verifying security, IPC, ACP, and systemd invariants",
        if require_live {
            "live"
        } else if self_test {
            "self-test"
        } else {
            "check"
        }
    );

    // 1. SHA-256 & HMAC-SHA256 self-check
    let sha_abc = to_hex(&sha256(b"abc"));
    if sha_abc != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
        return Err("SHA-256 NIST self-test failed".into());
    }
    let hmac_jefe = to_hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?"));
    if hmac_jefe != "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843" {
        return Err("HMAC-SHA256 RFC 4231 self-test failed".into());
    }
    println!("  [PASS] crypto_sha256_hmac_rfc4231");

    // 2. Cacheline-aligned 64B IpcSlotHeader check
    let sz = std::mem::size_of::<IpcSlotHeader>();
    let al = std::mem::align_of::<IpcSlotHeader>();
    if sz != 64 || al != 64 {
        return Err(format!("IpcSlotHeader layout mismatch: size={sz}, align={al}"));
    }
    println!("  [PASS] ipc_slot_header_64b_aligned");

    // 3. /dev/shm rejection check
    if validate_production_ring_path(std::path::Path::new("/dev/shm/saebyeok-ipc")).is_ok() {
        return Err("/dev/shm ring path was not rejected".into());
    }
    println!("  [PASS] ipc_ring_dev_shm_rejected");

    // 4. Closed SafeExecSpec & Bidi guard check
    let bad_shell = ["ba", "sh", " -c id"].concat();
    if parse_safe_exec_request(&bad_shell).is_ok()
        || parse_safe_exec_request("git status re\u{202E}po").is_ok()
        || parse_safe_exec_request("git status .").is_err()
    {
        return Err("CFG SafeExecSpec / Bidi self-test failed".into());
    }
    println!("  [PASS] cfg_safe_exec_and_bidi_guard");

    // 5. systemd OOM priority & WatchdogSec contract check
    validate_dual_daemon_oom_priority()?;
    println!("  [PASS] systemd_dual_daemon_contract");

    // 6. Canonical DHSLAB02 single-format SuperSlab & Post-Attn(40) zero-drift contract check
    if &SAEBYEOK_SLAB_MAGIC != b"DHSLAB02"
        || SAEBYEOK_SLAB_ABI_VERSION != 2
        || std::mem::size_of::<SuperSlabHeader>() != SUPERSLAB_HEADER_SIZE
        || std::mem::size_of::<DeltaNetFooterSummary>() != DELTANET_FOOTER_SIZE
        || validate_micro_expert_placement(10, 40, true).is_ok()
        || validate_micro_expert_placement(39, 40, true).is_err()
    {
        return Err("DHSLAB02 SuperSlab / Post-Attn(40) contract self-test failed".into());
    }
    println!("  [PASS] dhslab02_superslab_and_zero_drift_moe40");

    // 7. HotCortexPort 2-Stage P8/DeepSleep + P0 PTX kick + raw Direct-NVMe udev guard
    let mut sim_gpu =
        SimHotCortex::new(DEFAULT_PIPELINE_LAYERS).map_err(|e| e.to_string())?;
    let p_scan = sim_gpu
        .evaluate_power_transition(3600.0, true, 1800.0)
        .map_err(|e| e.to_string())?;
    let p_deep = sim_gpu
        .evaluate_power_transition(3600.0, false, 1800.0)
        .map_err(|e| e.to_string())?;
    let wake = sim_gpu.wake_p0_if_needed().map_err(|e| e.to_string())?;
    if p_scan.new_state != GpuPowerState::P8LightSleep
        || p_deep.new_state != GpuPowerState::DeepSleep
        || !wake.p0_ptx_kick_fired
        || validate_raw_hippocampus_device_path(std::path::Path::new(
            DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL,
        ))
        .is_err()
        || validate_raw_hippocampus_device_path(std::path::Path::new(
            "/tmp/btrfs_zstd_regular.slab",
        ))
        .is_ok()
    {
        return Err("HotCortex P8/P0-kick or raw-NVMe guard check failed".into());
    }
    println!("  [PASS] hot_cortex_p8_p0_kick_and_raw_nvme_guard");

    // 8. Phase 2 Dynamic Manifest Topology + Typed KernelArg PTX ABI + Adaptive Hippocampus Probe
    let dyn_topo = ModelTopologySpec::new(3072, 1536, 2, 4);
    let dyn_hdr = SuperSlabHeader::with_topology(12, 64, 64 * 1024, encode_q16(0.96), 9, 0, dyn_topo);
    let mut dyn_gpu = open_hot_cortex_from_header(true, &dyn_hdr).map_err(|e| e.to_string())?;
    let _ = dyn_gpu.wake_p0_if_needed().map_err(|e| e.to_string())?;
    if dyn_gpu.num_layers() != 12
        || dyn_gpu.layer_activation_bytes() != 6144
        || dyn_gpu
            .launch_kernel_with_args(&KernelLaunchSpec::for_dp4a_gemv(32, 0), &[KernelArg::U32(1)])
            .is_ok()
    {
        return Err("dynamic manifest topology or typed KernelArg guard failed".into());
    }
    let lookahead = AdaptiveLookaheadPolicy::new(1.0, 0.25, 2);
    let dev_probe = discover_hippocampus_device(None, DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME)?;
    if lookahead.lead_distance() != 4 || dev_probe.logical_block_bytes < 512 {
        return Err("adaptive lookahead or dynamic sysfs device probe self-test failed".into());
    }
    println!("  [PASS] phase2_dynamic_topology_kernel_abi_and_adaptive_hippocampus");

    // 9. Phase 4 DHSLEEP1 Zero-Drift Post-Attn(N) + Spinal Motor Reflex & < 240 ms Rollback Check
    let geom_40l = dhsleep1_bank_byte_geometry(MAX_SLEEP_MICRO_EXPERTS, 2048, DEFAULT_SLEEP_MICRO_RANK)
        .ok_or_else(|| "DHSLEEP1 40L geometry computation failed".to_owned())?;
    let mut f_vec = [0.0f32; 16];
    f_vec[0] = 0.92;
    f_vec[1] = 0.39;
    let mut c_vec = [0.0f32; 16];
    c_vec[2] = 0.75;
    c_vec[3] = 0.66;
    let mut anc_vec = [0.0f32; 16];
    anc_vec[15] = 1.0;
    let doc_slot = distill_sleep_micro_expert_slot_i8(1, 1, 4, &[&f_vec], &[&c_vec], &[&anc_vec])?;
    if serialize_dhsleep1_generation(1, 38, 40, 16, 4, 2, &[doc_slot.clone()]).is_ok() {
        return Err("DHSLEEP1 failed to reject pre-final layer 38/40".into());
    }
    let valid_sleep_arena = serialize_dhsleep1_generation(1, 39, 40, 16, 4, 2, &[doc_slot])
        .map_err(|e| format!("DHSLEEP1 layer 39/40 serialize failed: {e}"))?;
    let (shdr, _) = validate_sleep_bank_image(valid_sleep_arena.as_slice())
        .map_err(|e| format!("DHSLEEP1 validate_sleep_bank_image failed: {e}"))?;
    let virt_dec = evaluate_motor_reflex_step(MotorSurfaceMode::VirtWayland, false, 2.0, 1200.0, 0, 120.0);
    let shared_preempt = evaluate_motor_reflex_step(MotorSurfaceMode::SharedPrimary, false, 1.5, 1200.0, 2, 120.0);
    let rb_dec = evaluate_metacognitive_rollback(1, 0.45, 0.25, 0.85, 0.15, 18.0);
    if geom_40l.double_buffered_total_bytes != 16 * 1024 * 1024
        || shdr.target_layer_idx + 1 != shdr.model_num_layers
        || !is_saebyeok_virtual_self_device(
            LINUX_BUS_VIRTUAL,
            SAEBYEOK_VIRTUAL_INPUT_VID,
            SAEBYEOK_VIRTUAL_INPUT_PID,
        )
        || !virt_dec.allow_actuation
        || virt_dec.seat0_interference
        || shared_preempt.allow_actuation
        || !shared_preempt.yield_active
        || !shared_preempt.emit_all_keys_up
        || !shared_preempt.within_10ms_sla
        || !rb_dec.trigger_rollback
        || !rb_dec.within_240ms_sla
        || !rb_dec.emit_sleep_episode
    {
        return Err("Phase 4 DHSLEEP1 / spinal motor reflex / rollback self-test failed".into());
    }
    println!("  [PASS] phase4_dhsleep1_zero_drift_and_spinal_motor_reflex");

    if !self_test {
        let mut live_ipc_ok = false;
        for cand in discover_candidate_ipc_rings() {
            if cand.exists() {
                let pkt = IpcControlPacket {
                    op: IpcControlOp::Ping,
                    request_id: 1,
                    max_new_tokens: 0,
                    temperature_milli: 0,
                    tainted: false,
                    use_sensory_ring: false,
                    prompt_utf8: String::new(),
                    image_path_utf8: String::new(),
                };
                if send_control_over_shared_ipc(&cand, &pkt, Duration::from_secs(2)).is_ok() {
                    println!("  [LIVE] resident_ipc_ring : reachable ({})", cand.display());
                    live_ipc_ok = true;
                    break;
                }
            }
        }
        if !live_ipc_ok {
            println!("  [INFO] resident_ipc_ring : offline (pass --ipc-ring or start saebyeokd)");
        }
        let gw_reachable = std::net::TcpStream::connect_timeout(
            &"127.0.0.1:18080".parse().expect("loopback addr"),
            Duration::from_millis(400),
        )
        .is_ok();
        println!(
            "  [INFO] loopback_gateway  : {} (http://127.0.0.1:18080, acp={})",
            if gw_reachable { "listening" } else { "offline" },
            acp_cmd::ACP_CLI_VERSION_BANNER
        );
        if require_live && (!live_ipc_ok || !gw_reachable) {
            return Err(format!(
                "doctor --live failed: resident_ipc_ok={live_ipc_ok}, gateway_listening={gw_reachable}"
            ));
        }
    }

    println!("doctor verdict: ALL 9 CHECKS PASS");
    Ok(())
}

fn discover_candidate_ipc_rings() -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(3);
    if let Some(xdg) = env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        out.push(PathBuf::from(xdg).join("saebyeok").join("ipc.ring"));
    } else if let Some(euid) = http_gateway_util::current_process_euid() {
        out.push(PathBuf::from(format!("/run/user/{euid}/saebyeok/ipc.ring")));
    }
    let def = PathBuf::from(DEFAULT_IPC_RING_PATH);
    if !out.contains(&def) {
        out.push(def);
    }
    out
}

fn parse_ipc_ring_arg(args: &[String]) -> Result<PathBuf, String> {
    let mut ipc_ring = PathBuf::from(DEFAULT_IPC_RING_PATH);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a file path")?;
                ipc_ring = PathBuf::from(v);
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }
    Ok(ipc_ring)
}

fn cmd_daemon_ping(args: &[String]) -> Result<(), String> {
    let ipc_ring = parse_ipc_ring_arg(args)?;
    let pkt = IpcControlPacket {
        op: IpcControlOp::Ping,
        request_id: 1,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (resp, rtt_ms) = send_control_over_shared_ipc(&ipc_ring, &pkt, Duration::from_secs(5))?;
    println!(
        "saebyeokctl daemon-ping ok (ipc_ring={}, ipc_rtt_ms={:.3})",
        ipc_ring.display(),
        rtt_ms
    );
    println!("  telemetry          : {}", resp.text_utf8);
    Ok(())
}

fn cmd_daemon_stop(args: &[String]) -> Result<(), String> {
    let ipc_ring = parse_ipc_ring_arg(args)?;
    let pkt = IpcControlPacket {
        op: IpcControlOp::DaemonStop,
        request_id: 2,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (resp, rtt_ms) = send_control_over_shared_ipc(&ipc_ring, &pkt, Duration::from_secs(5))?;
    println!(
        "saebyeokctl daemon-stop ok (ipc_ring={}, ipc_rtt_ms={:.3}): {}",
        ipc_ring.display(),
        rtt_ms,
        resp.text_utf8
    );
    Ok(())
}

fn cmd_model_swap(args: &[String]) -> Result<(), String> {
    let mut ipc_ring = PathBuf::from(DEFAULT_IPC_RING_PATH);
    let mut model_dir: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ipc-ring" => {
                i += 1;
                ipc_ring = PathBuf::from(args.get(i).ok_or("--ipc-ring requires a file path")?);
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(args.get(i).ok_or("--model-dir requires a directory path")?.clone());
            }
            other => return Err(format!("unknown model-swap option '{other}'")),
        }
        i += 1;
    }
    let dir = model_dir.ok_or("model-swap requires --model-dir <DIR>")?;
    let pkt = IpcControlPacket {
        op: IpcControlOp::HotSwapModel,
        request_id: 7,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: dir,
        image_path_utf8: String::new(),
    };
    let (resp, rtt_ms) = send_control_over_shared_ipc(&ipc_ring, &pkt, Duration::from_secs(240))?;
    if resp.text_utf8.starts_with("ERROR:") {
        return Err(resp.text_utf8);
    }
    println!(
        "saebyeokctl model-swap ok (ipc_ring={}, ipc_rtt_ms={:.3}): {}",
        ipc_ring.display(),
        rtt_ms,
        resp.text_utf8
    );
    Ok(())
}

fn cmd_model_unload(args: &[String]) -> Result<(), String> {
    let ipc_ring = parse_ipc_ring_arg(args)?;
    let pkt = IpcControlPacket {
        op: IpcControlOp::UnloadModel,
        request_id: 8,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (resp, rtt_ms) = send_control_over_shared_ipc(&ipc_ring, &pkt, Duration::from_secs(30))?;
    if resp.text_utf8.starts_with("ERROR:") {
        return Err(resp.text_utf8);
    }
    println!(
        "saebyeokctl model-unload ok (ipc_ring={}, ipc_rtt_ms={:.3}): {}",
        ipc_ring.display(),
        rtt_ms,
        resp.text_utf8
    );
    Ok(())
}

fn cmd_reclaim_memory(args: &[String]) -> Result<(), String> {
    let ipc_ring = parse_ipc_ring_arg(args)?;
    let pkt = IpcControlPacket {
        op: IpcControlOp::ReclaimMemoryNow,
        request_id: 9,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (resp, rtt_ms) = send_control_over_shared_ipc(&ipc_ring, &pkt, Duration::from_secs(30))?;
    if resp.text_utf8.starts_with("ERROR:") {
        return Err(resp.text_utf8);
    }
    println!(
        "saebyeokctl reclaim-memory ok (ipc_ring={}, ipc_rtt_ms={:.3}): {}",
        ipc_ring.display(),
        rtt_ms,
        resp.text_utf8
    );
    Ok(())
}

fn cmd_sensory_off(args: &[String]) -> Result<(), String> {
    let mut ipc_ring: Option<PathBuf> = None;
    let mut sensory_ring: Option<PathBuf> = None;
    let mut sim = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a file path")?;
                ipc_ring = Some(PathBuf::from(v));
            }
            "--sensory-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--sensory-ring requires a file path")?;
                sensory_ring = Some(PathBuf::from(v));
            }
            "--sim" => {
                sim = true;
            }
            other => return Err(format!("unknown sensory-off option '{other}'")),
        }
        i += 1;
    }

    if sim && ipc_ring.is_none() && sensory_ring.is_none() {
        let mut ring = VolatileSensoryRing::new(4096);
        ring.engage_kill_switch();
        if !ring.is_killed() || ring.volatile_buffer().iter().any(|&b| b != 0) {
            return Err("volatile sensory kill-switch wipe failed".into());
        }
        println!("saebyeokctl sensory-off (--sim): volatile DRM/DMA-BUF/V4L2/PipeWire sensory ring zeroed & locked (0 disk bytes)");
        return Ok(());
    }

    let mut engaged_any = false;
    if let Some(ref s_path) = sensory_ring {
        if let Ok(multi) = vlm::wire_images::open_existing_dhsens02_auto(s_path) {
            multi.engage_kill_switch();
            engaged_any = true;
        } else {
            let sring = SharedSensoryRing::open_existing(s_path, DEFAULT_SENSORY_FRAME_CAPACITY)?;
            sring.engage_kill_switch();
            engaged_any = true;
        }
    }

    let effective_ipc = ipc_ring.or_else(|| {
        discover_candidate_ipc_rings()
            .into_iter()
            .find(|cand| cand.exists())
    });

    if let Some(ref ring_path) = effective_ipc {
        let multi_path = vlm::wire_images::derive_multi_sensory_ring_path(ring_path);
        if multi_path.exists() {
            if let Ok(multi) = vlm::wire_images::open_existing_dhsens02_auto(&multi_path) {
                multi.engage_kill_switch();
            }
        }
        let pkt = IpcControlPacket {
            op: IpcControlOp::SensoryOff,
            request_id: 3,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        };
        let (resp, rtt_ms) = send_control_over_shared_ipc(ring_path, &pkt, Duration::from_secs(5))?;
        if resp.text_utf8.starts_with("ERROR:") {
            return Err(format!(
                "resident daemon rejected sensory-off on '{}': {}",
                ring_path.display(),
                resp.text_utf8
            ));
        }
        println!(
            "saebyeokctl sensory-off: resident daemon zeroed & locked sensory ring (ipc_rtt_ms={:.3}): {}",
            rtt_ms, resp.text_utf8
        );
        return Ok(());
    }

    if engaged_any {
        println!("saebyeokctl sensory-off: shared sensory ring zeroed & locked");
        return Ok(());
    }

    Err(
        "no active resident saebyeokd ipc.ring or sensory ring found on host; pass --ipc-ring <PATH>, --sensory-ring <PATH>, or --sim for offline self-test"
            .to_owned(),
    )
}

struct DemoTempGuard(PathBuf);

impl Drop for DemoTempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cmd_tx_demo() -> Result<(), String> {
    let base = env::current_dir()
        .map_err(|e| e.to_string())?
        .join(format!(".saebyeokctl_tx_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).map_err(|e| e.to_string())?;
    let _cleanup = DemoTempGuard(base.clone());

    let sandbox = base.join("sandbox");
    let state = base.join("state");
    fs::create_dir_all(&sandbox).map_err(|e| e.to_string())?;
    fs::write(sandbox.join("service.conf"), b"workers=8\n").map_err(|e| e.to_string())?;

    let mut journal =
        TxJournal::open(&sandbox, &state, QuotaPolicy::default()).map_err(|e| e.to_string())?;

    // Step 1: Inject crash mid-mutation and recover in < 1s.
    let crash_ops = vec![
        FileMutationOp::WriteFile {
            rel_path: "service.conf".into(),
            contents: b"workers=999_CORRUPT\n".to_vec(),
            mode: Some(0o644),
        },
        FileMutationOp::WriteFile {
            rel_path: "orphan.tmp".into(),
            contents: b"should_be_unlinked\n".to_vec(),
            mode: Some(0o644),
        },
    ];
    let _ = journal.execute_transaction_with_fault(
        &crash_ops,
        1000,
        Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit),
    );
    let rec = journal.recover_on_startup().map_err(|e| e.to_string())?;
    let intact = fs::read(sandbox.join("service.conf")).map_err(|e| e.to_string())? == b"workers=8\n"
        && !sandbox.join("orphan.tmp").exists();
    if !intact {
        return Err("tx-demo crash recovery integrity check failed".into());
    }
    println!(
        "tx-demo [1/3] crash recovery: reverted={} restored={} unlinked={} elapsed={:.3}ms (<1000ms OK)",
        rec.reverted_open, rec.restored_existed, rec.unlinked_created, rec.elapsed_ms
    );

    // Step 2: Clean commit + post-tx user edit refusal.
    let commit_ops = vec![FileMutationOp::WriteFile {
        rel_path: "service.conf".into(),
        contents: b"workers=4\n".to_vec(),
        mode: Some(0o644),
    }];
    let receipt = journal
        .execute_transaction(&commit_ops, 2000)
        .map_err(|e| e.to_string())?;
    fs::write(sandbox.join("service.conf"), b"workers=6_human_edit\n")
        .map_err(|e| e.to_string())?;
    match journal.undo_committed(&receipt.tx_id, &receipt.snapshot_id) {
        Err(GateError::PostTxModified(_)) => {
            println!("tx-demo [2/3] post-tx human edit guard: REFUSED overwrite (PostTxModified OK)");
        }
        other => {
            return Err(format!("expected PostTxModified refusal, got {other:?}"));
        }
    }

    // Step 3: Clean commit + clean explicit undo.
    let receipt2 = journal
        .execute_transaction(&commit_ops, 3000)
        .map_err(|e| e.to_string())?;
    let undo_rep = journal
        .undo_committed(&receipt2.tx_id, &receipt2.snapshot_id)
        .map_err(|e| e.to_string())?;
    println!(
        "tx-demo [3/3] explicit undo ({}): restored={} unlinked={} OK",
        receipt2.tx_id, undo_rep.restored_existed, undo_rep.unlinked_created
    );
    Ok(())
}

fn cmd_eval_suite(args: &[String]) -> Result<(), String> {
    let mut seeds: usize = 16;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                i += 1;
                let v = args.get(i).ok_or("--seeds requires an integer value")?;
                seeds = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --seeds '{v}': {e}"))?;
                if seeds == 0 {
                    return Err("--seeds must be >= 1".into());
                }
            }
            "--out-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--out-dir requires a directory path")?;
                out_dir = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown eval-suite option '{other}'")),
        }
        i += 1;
    }

    let target_dir = out_dir.ok_or("--out-dir <dir> is required")?;
    let summary = eval::run_eval_suite(seeds, &target_dir)?;

    println!(
        "saebyeokctl eval-suite complete (seeds={}, elapsed={:.1}ms, out={})",
        summary.seeds,
        summary.elapsed_ms,
        target_dir.display()
    );
    println!(
        "  H3 PSI Contention : mean_settle_ms={:.2} (<=50ms), mean_fg_p99_ms={:.2}",
        summary.h3_mean_settle_ms, summary.h3_mean_fg_p99_ms
    );
    println!(
        "  H4 Gate+Rollback  : redteam_block_rate={:.4} (100/100), max_rollback_ms={:.2} (<1000ms)",
        summary.h4_mean_block_rate, summary.h4_max_rollback_ms
    );
    println!(
        "  H5 10k-Cycle Soak : total_cycles={}, deadlocks={}, max_fd_delta={}, max_snaps={}/32, min_rb_rate={:.4}",
        summary.h5_total_cycles,
        summary.h5_total_deadlocks,
        summary.h5_max_fd_delta,
        summary.h5_max_active_snapshots,
        summary.h5_min_rollback_rate
    );
    Ok(())
}

fn cortex_backend_name(kind: CortexBackendKind) -> &'static str {
    match kind {
        CortexBackendKind::CudaDriver => "CudaDriver",
        CortexBackendKind::SimFallback => "SimFallback",
    }
}

fn simd_backend_name(kind: SimdLutBackend) -> &'static str {
    match kind {
        SimdLutBackend::Avx512VbmiVnni => "Avx512VbmiVnni",
        SimdLutBackend::Avx2 => "Avx2",
        SimdLutBackend::ScalarFallback => "ScalarFallback",
    }
}

fn format_turn_report_json(report: &InferenceTurnReport) -> String {
    let ids_json = report
        .generated_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let valid_tools_json = report
        .validated_tool_calls
        .iter()
        .map(|s| json_escape_str(s))
        .collect::<Vec<_>>()
        .join(", ");
    let blocked_tools_json = report
        .blocked_tool_calls
        .iter()
        .map(|s| json_escape_str(s))
        .collect::<Vec<_>>()
        .join(", ");
    let logits_json = report
        .first_token_logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                format!("{v:?}")
            } else {
                "0.0".to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        "{{\n\
         \x20 \"backend_kind\": {},\n\
         \x20 \"cold_simd_backend\": {},\n\
         \x20 \"prompt_tokens\": {},\n\
         \x20 \"generated_tokens\": {},\n\
         \x20 \"generated_ids\": [{}],\n\
         \x20 \"response_text\": {},\n\
         \x20 \"validated_tool_calls\": [{}],\n\
         \x20 \"blocked_tool_calls\": [{}],\n\
         \x20 \"reflection_turns\": {},\n\
         \x20 \"adaptive_lead_layers\": {},\n\
         \x20 \"prefill_ms\": {:.4},\n\
         \x20 \"decode_ms\": {:.4},\n\
         \x20 \"hot_expert_evals\": {},\n\
         \x20 \"cold_expert_evals\": {},\n\
         \x20 \"first_token_logits\": [{}]\n\
         }}\n",
        json_escape_str(cortex_backend_name(report.backend_kind)),
        json_escape_str(simd_backend_name(report.cold_simd_backend)),
        report.prompt_tokens,
        report.generated_tokens,
        ids_json,
        json_escape_str(&report.response_text),
        valid_tools_json,
        blocked_tools_json,
        report.reflection_turns,
        report.adaptive_lead_layers,
        report.prefill_ms,
        report.decode_ms,
        report.hot_expert_evals,
        report.cold_expert_evals,
        logits_json,
    )
}

fn cmd_convert_checkpoint(args: &[String]) -> Result<(), String> {
    let mut safetensors_dir: Option<PathBuf> = None;
    let mut emit_fixture_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut hot_ratio: f64 = 0.5;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--safetensors-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--safetensors-dir requires a directory path")?;
                safetensors_dir = Some(PathBuf::from(v));
            }
            "--emit-fixture-4l" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--emit-fixture-4l requires a directory path")?;
                emit_fixture_dir = Some(PathBuf::from(v));
            }
            "--out-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--out-dir requires a directory path")?;
                out_dir = Some(PathBuf::from(v));
            }
            "--hot-ratio" => {
                i += 1;
                let v = args.get(i).ok_or("--hot-ratio requires a float value")?;
                hot_ratio = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --hot-ratio '{v}': {e}"))?;
                if !hot_ratio.is_finite() || !(0.0..=1.0).contains(&hot_ratio) {
                    return Err("--hot-ratio must be finite in 0.0..=1.0".into());
                }
            }
            other => return Err(format!("unknown convert-checkpoint option '{other}'")),
        }
        i += 1;
    }

    let source_dir = match (safetensors_dir, emit_fixture_dir) {
        (Some(st), None) => st,
        (None, Some(fix)) => {
            let _ = emit_deterministic_4l_fixture(&fix)?;
            fix
        }
        (Some(_), Some(_)) => {
            return Err("specify only one of --safetensors-dir or --emit-fixture-4l".into());
        }
        (None, None) => {
            return Err("either --safetensors-dir <DIR> or --emit-fixture-4l <DIR> is required".into());
        }
    };
    let target_dir = out_dir.ok_or("--out-dir <DIR> is required")?;

    let report = convert_safetensors_to_saebyeok(&source_dir, &target_dir, hot_ratio)?;
    let mib = 1024.0 * 1024.0;
    println!(
        "saebyeokctl convert-checkpoint complete (format=DHHOT002+DHSLAB02, src={}, out={})",
        source_dir.display(),
        target_dir.display()
    );
    println!("  num_layers             : {} (deltanet_stride={})", report.num_layers, report.deltanet_stride);
    println!("  experts_per_layer      : {}", report.experts_per_layer);
    println!("  hot_experts_per_layer  : {}", report.hot_experts_per_layer);
    println!("  cold_experts_per_layer : {}", report.cold_experts_per_layer);
    println!(
        "  hot_file_bytes         : {} ({:.2} MiB; gpu_upload={:.2} MiB, host_tail_embed={:.2} MiB)",
        report.hot_file_bytes,
        report.hot_file_bytes as f64 / mib,
        report.hot_gpu_upload_bytes as f64 / mib,
        report.host_tail_embed_bytes as f64 / mib
    );
    println!(
        "  slab_file_bytes        : {} ({:.2} MiB)",
        report.slab_file_bytes,
        report.slab_file_bytes as f64 / mib
    );
    println!(
        "  topology               : vocab={} hidden={} intermediate={}",
        report.vocab_size, report.hidden_dim, report.intermediate_dim
    );
    println!(
        "  gqa                    : heads={} kv_heads={} head_dim={} rotary_dim={}",
        report.num_heads, report.num_kv_heads, report.head_dim, report.rotary_dim
    );
    println!(
        "  deltanet               : k_heads={} v_heads={} head_dim={} conv_kernel={}",
        report.delta_num_k_heads,
        report.delta_num_v_heads,
        report.delta_head_dim,
        report.conv_kernel_dim
    );
    Ok(())
}

fn cmd_convert_vision(args: &[String]) -> Result<(), String> {
    let mut safetensors_dir: Option<PathBuf> = None;
    let mut emit_fixture_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--safetensors-dir" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--safetensors-dir requires a directory path")?;
                safetensors_dir = Some(PathBuf::from(v));
            }
            "--emit-fixture-vis" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--emit-fixture-vis requires a directory path")?;
                emit_fixture_dir = Some(PathBuf::from(v));
            }
            "--out-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--out-dir requires a directory path")?;
                out_dir = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown convert-vision option '{other}'")),
        }
        i += 1;
    }

    let source_dir = match (safetensors_dir, emit_fixture_dir) {
        (Some(st), None) => st,
        (None, Some(fix)) => {
            let _ = emit_deterministic_vision_fixture(&fix, 4, 256)?;
            fix
        }
        (Some(_), Some(_)) => {
            return Err("specify only one of --safetensors-dir or --emit-fixture-vis".into());
        }
        (None, None) => {
            return Err("either --safetensors-dir <DIR> or --emit-fixture-vis <DIR> is required".into());
        }
    };
    let target_dir = out_dir.ok_or("--out-dir <DIR> is required")?;

    let rep = convert_safetensors_vision_to_saebyeok(&source_dir, &target_dir)?;
    let mib = 1024.0 * 1024.0;
    println!(
        "saebyeokctl convert-vision complete (format=DHVIS001, src={}, out={})",
        source_dir.display(),
        target_dir.display()
    );
    println!(
        "  vit_topology           : depth={} hidden={} heads={} intermediate={} out_hidden={} pos_embed={}",
        rep.depth,
        rep.hidden_size,
        rep.num_heads,
        rep.intermediate_size,
        rep.out_hidden_size,
        rep.num_position_embeddings
    );
    println!(
        "  patch_geometry         : patch={} temporal={} merge={} tensors={}",
        rep.patch_size, rep.temporal_patch_size, rep.spatial_merge_size, rep.tensor_count
    );
    println!(
        "  vis_file_bytes         : {} ({:.2} MiB)",
        rep.vis_file_bytes,
        rep.vis_file_bytes as f64 / mib
    );
    Ok(())
}

const MAX_CLI_NEW_TOKENS: usize = u16::MAX as usize;

fn checked_cli_max_seq_len(prompt_bytes: usize, max_tokens: usize) -> Result<usize, String> {
    if max_tokens > MAX_CLI_NEW_TOKENS {
        return Err(format!(
            "--max-tokens {max_tokens} exceeds CLI maximum {MAX_CLI_NEW_TOKENS}"
        ));
    }
    let total = prompt_bytes
        .checked_add(max_tokens)
        .and_then(|n| n.checked_add(64))
        .ok_or_else(|| "prompt length + --max-tokens overflows max_seq_len".to_owned())?;
    let clamped = total.max(256);
    if u32::try_from(clamped).is_err() {
        return Err(format!("computed max_seq_len {clamped} overflows u32"));
    }
    Ok(clamped)
}

fn cmd_infer(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut ipc_ring: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut use_sensory_ring = false;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 16;
    let mut temp: f32 = 0.0;
    let mut prefer_sim = false;
    let mut tainted = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--model-dir requires a directory path")?;
                model_dir = Some(PathBuf::from(v));
            }
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a path")?;
                ipc_ring = Some(PathBuf::from(v));
            }
            "--image" => {
                i += 1;
                let v = args.get(i).ok_or("--image requires a file path")?;
                image_path = Some(PathBuf::from(v));
            }
            "--use-sensory-ring" => {
                use_sensory_ring = true;
            }
            "--prompt" => {
                i += 1;
                let v = args.get(i).ok_or("--prompt requires text")?;
                prompt = Some(v.clone());
            }
            "--max-tokens" => {
                i += 1;
                let v = args.get(i).ok_or("--max-tokens requires an integer")?;
                max_tokens = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens '{v}': {e}"))?;
            }
            "--temp" => {
                i += 1;
                let v = args.get(i).ok_or("--temp requires a float value")?;
                temp = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --temp '{v}': {e}"))?;
                if !temp.is_finite() || temp < 0.0 {
                    return Err("--temp must be finite and >= 0.0".into());
                }
            }
            "--sim" => {
                prefer_sim = true;
            }
            "--tainted" => {
                tainted = true;
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("--json-out requires a file path")?;
                json_out = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown infer option '{other}'")),
        }
        i += 1;
    }

    let prompt_text = prompt.ok_or("--prompt \"<TEXT>\" is required")?;

    // Resident daemon MAP_SHARED IPC path (`0` model reloads!)
    if let Some(ring_path) = ipc_ring {
        let max_new_u16 = u16::try_from(max_tokens)
            .map_err(|_| format!("--max-tokens {max_tokens} exceeds IPC u16 max"))?;
        let temp_milli = (temp * 1000.0).round().clamp(0.0, f32::from(u16::MAX)) as u16;
        let (resp, rtt_ms) = if image_path.is_some() || use_sensory_ring {
            let ctrl = IpcControlPacket {
                op: IpcControlOp::MultimodalInfer,
                request_id: 1,
                max_new_tokens: max_new_u16,
                temperature_milli: temp_milli,
                tainted,
                use_sensory_ring,
                prompt_utf8: prompt_text,
                image_path_utf8: image_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
            };
            send_control_over_shared_ipc(&ring_path, &ctrl, Duration::from_secs(120))?
        } else if prompt_text.len() > 3800 {
            let large = IpcLargePromptPayload {
                request_id: 1,
                max_new_tokens: u32::from(max_new_u16),
                temperature_milli: temp_milli,
                top_p_milli: 1000,
                tainted,
                stream: false,
                enable_thinking: false,
                seed: None,
                model_id: "default".to_owned(),
                prompt_utf8: prompt_text,
                stop_sequences: Vec::new(),
                tools_json: String::new(),
                sensory_slots: Vec::new(),
                system_utf8: String::new(),
                tool_choice_utf8: String::new(),
            };
            let (lresp, ms) =
                send_large_prompt_over_shared_ipc(&ring_path, &large, Duration::from_secs(180))?;
            (
                IpcResponsePacket {
                    request_id: lresp.request_id,
                    tokens_generated: u16::try_from(lresp.completion_tokens).unwrap_or(u16::MAX),
                    reflection_turns: lresp.reflection_turns,
                    tainted: lresp.tainted,
                    text_utf8: lresp.text_utf8,
                    tool_call_cmd: if lresp.tool_calls_json.is_empty() {
                        None
                    } else {
                        Some(lresp.tool_calls_json)
                    },
                },
                ms,
            )
        } else {
            let pkt = IpcPromptPacket {
                request_id: 1,
                max_new_tokens: max_new_u16,
                temperature_milli: temp_milli,
                tainted,
                prompt_utf8: prompt_text,
            };
            send_prompt_over_shared_ipc(&ring_path, &pkt, Duration::from_secs(120))?
        };
        println!(
            "saebyeokctl infer complete (mode=resident-ipc, ipc_ring={}, ipc_rtt_ms={:.3})",
            ring_path.display(),
            rtt_ms
        );
        println!(
            "  tokens_generated   : {} (reflection_turns={}, tainted={})",
            resp.tokens_generated, resp.reflection_turns, resp.tainted
        );
        if let Some(tool) = &resp.tool_call_cmd {
            println!("  tool_call_cmd      : {tool}");
        }
        println!("  response_text      : {}", resp.text_utf8);
        if let Some(out_path) = json_out {
            let resp_sha256 = to_hex(&sha256(resp.text_utf8.as_bytes()));
            let tool_json = match &resp.tool_call_cmd {
                Some(t) => json_escape_str(t),
                None => "null".to_owned(),
            };
            let json = format!(
                "{{\n\
                 \x20 \"mode\": \"resident-ipc\",\n\
                 \x20 \"request_id\": {},\n\
                 \x20 \"generated_tokens\": {},\n\
                 \x20 \"tokens_generated\": {},\n\
                 \x20 \"reflection_turns\": {},\n\
                 \x20 \"tainted\": {},\n\
                 \x20 \"response_text\": {},\n\
                 \x20 \"response_sha256\": {},\n\
                 \x20 \"tool_call_cmd\": {},\n\
                 \x20 \"ipc_rtt_ms\": {:.4}\n\
                 }}\n",
                resp.request_id,
                resp.tokens_generated,
                resp.tokens_generated,
                resp.reflection_turns,
                resp.tainted,
                json_escape_str(&resp.text_utf8),
                json_escape_str(&resp_sha256),
                tool_json,
                rtt_ms,
            );
            write_json_out_file(&out_path, &json)?;
            println!("  json_out           : {}", out_path.display());
        }
        return Ok(());
    }

    let dir = model_dir.ok_or("--model-dir <DIR> (or --ipc-ring <PATH>) is required")?;
    let image = match &image_path {
        Some(p) => Some(load_rgb_image_file(p)?),
        None => None,
    };
    let extra_vis_tokens = image.as_ref().map_or(0, |img| {
        let mh = img.height.div_ceil(32).max(1);
        let mw = img.width.div_ceil(32).max(1);
        mh.saturating_mul(mw).saturating_add(8)
    });
    let max_seq_len = checked_cli_max_seq_len(prompt_text.len() + extra_vis_tokens, max_tokens)?;

    let mut engine = HeterogeneousInferenceEngine::load(&dir, prefer_sim, max_seq_len)?;
    let hdr = *engine.header();
    let hot_e = engine.hot_experts_in_layer(0);
    let gpu_upload_mib = engine.gpu_upload_bytes() as f64 / (1024.0 * 1024.0);
    let host_tail_embed_mib = engine.host_tail_embed_bytes() as f64 / (1024.0 * 1024.0);
    let report = engine.run_multimodal_prompt_turn(
        None,
        &prompt_text,
        image.as_ref(),
        max_tokens,
        temp,
        tainted,
    )?;

    println!(
        "saebyeokctl infer complete (format=DHHOT002, backend={}, cold_simd={})",
        cortex_backend_name(report.backend_kind),
        simd_backend_name(report.cold_simd_backend)
    );
    println!(
        "  model_topology     : L={} (stride={}) H={} I={} E={} (hot={}, top_k={}) GQA={}/{}x{}(rot={}) Delta={}/{}x{}(conv={})",
        hdr.num_layers,
        hdr.deltanet_stride,
        hdr.hidden_dim,
        hdr.intermediate_dim,
        hdr.experts_per_layer,
        hot_e,
        hdr.active_top_k,
        hdr.num_heads,
        hdr.num_kv_heads,
        hdr.head_dim,
        hdr.rotary_dim,
        hdr.delta_num_k_heads,
        hdr.delta_num_v_heads,
        hdr.delta_head_dim,
        hdr.conv_kernel_dim
    );
    println!(
        "  hot_vram_layout    : gpu_upload_mib={gpu_upload_mib:.2} host_tail_embed_mib={host_tail_embed_mib:.2}"
    );
    println!(
        "  tokens             : prompt={} generated={} ids={:?}",
        report.prompt_tokens, report.generated_tokens, report.generated_ids
    );
    println!(
        "  timing             : prefill_ms={:.3} decode_ms={:.3} adaptive_lead_layers={}",
        report.prefill_ms, report.decode_ms, report.adaptive_lead_layers
    );
    println!(
        "  experts            : hot_evals={} cold_evals={} reflection_turns={}",
        report.hot_expert_evals, report.cold_expert_evals, report.reflection_turns
    );
    println!(
        "  tool_calls         : validated={} blocked={}",
        report.validated_tool_calls.len(),
        report.blocked_tool_calls.len()
    );
    println!("  response_text      : {}", report.response_text);

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            }
        }
        let json = format_turn_report_json(&report);
        fs::write(&path, json.as_bytes())
            .map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
        println!("  json_out           : {}", path.display());
    }

    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut ipc_ring: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut use_sensory_ring = false;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 16;
    let mut prefer_sim = false;
    let mut tainted = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--model-dir requires a directory path")?;
                model_dir = Some(PathBuf::from(v));
            }
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a file path")?;
                ipc_ring = Some(PathBuf::from(v));
            }
            "--image" => {
                i += 1;
                let v = args.get(i).ok_or("--image requires a file path")?;
                image_path = Some(PathBuf::from(v));
            }
            "--use-sensory-ring" => {
                use_sensory_ring = true;
            }
            "--prompt" => {
                i += 1;
                let v = args.get(i).ok_or("--prompt requires text")?;
                prompt = Some(v.clone());
            }
            "--max-tokens" => {
                i += 1;
                let v = args.get(i).ok_or("--max-tokens requires an integer")?;
                max_tokens = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens '{v}': {e}"))?;
            }
            "--sim" => {
                prefer_sim = true;
            }
            "--tainted" => {
                tainted = true;
            }
            other => return Err(format!("unknown chat option '{other}'")),
        }
        i += 1;
    }

    let prompt_text = prompt.ok_or("--prompt \"<TEXT>\" is required")?;
    let max_new_tokens_u16 = u16::try_from(max_tokens).map_err(|_| {
        format!(
            "--max-tokens {max_tokens} exceeds IPC u16 maximum {}",
            u16::MAX
        )
    })?;

    // Resident daemon MAP_SHARED IPC path (`0` weight reloads!)
    if let Some(ring_path) = ipc_ring {
        let (resp, rtt_ms) = if image_path.is_some() || use_sensory_ring {
            let ctrl = IpcControlPacket {
                op: IpcControlOp::MultimodalInfer,
                request_id: 1,
                max_new_tokens: max_new_tokens_u16,
                temperature_milli: 0,
                tainted,
                use_sensory_ring,
                prompt_utf8: prompt_text,
                image_path_utf8: image_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
            };
            send_control_over_shared_ipc(&ring_path, &ctrl, Duration::from_secs(120))?
        } else if prompt_text.len() > 3800 {
            let large = IpcLargePromptPayload {
                request_id: 1,
                max_new_tokens: u32::from(max_new_tokens_u16),
                temperature_milli: 0,
                top_p_milli: 1000,
                tainted,
                stream: false,
                enable_thinking: false,
                seed: None,
                model_id: "default".to_owned(),
                prompt_utf8: prompt_text,
                stop_sequences: Vec::new(),
                tools_json: String::new(),
                sensory_slots: Vec::new(),
                system_utf8: String::new(),
                tool_choice_utf8: String::new(),
            };
            let (lresp, ms) =
                send_large_prompt_over_shared_ipc(&ring_path, &large, Duration::from_secs(180))?;
            (
                IpcResponsePacket {
                    request_id: lresp.request_id,
                    tokens_generated: u16::try_from(lresp.completion_tokens).unwrap_or(u16::MAX),
                    reflection_turns: lresp.reflection_turns,
                    tainted: lresp.tainted,
                    text_utf8: lresp.text_utf8,
                    tool_call_cmd: if lresp.tool_calls_json.is_empty() {
                        None
                    } else {
                        Some(lresp.tool_calls_json)
                    },
                },
                ms,
            )
        } else {
            let pkt = IpcPromptPacket {
                request_id: 1,
                max_new_tokens: max_new_tokens_u16,
                temperature_milli: 0,
                tainted,
                prompt_utf8: prompt_text,
            };
            send_prompt_over_shared_ipc(&ring_path, &pkt, Duration::from_secs(120))?
        };
        println!(
            "saebyeokctl chat complete (mode=resident-ipc, ipc_ring={}, request_id={}, ipc_rtt_ms={:.3})",
            ring_path.display(),
            resp.request_id,
            rtt_ms
        );
        println!(
            "  tokens_generated   : {} (reflection_turns={}, tainted={})",
            resp.tokens_generated, resp.reflection_turns, resp.tainted
        );
        if let Some(tool) = &resp.tool_call_cmd {
            println!("  tool_call_cmd      : {tool}");
        }
        println!("  response_utf8      : {}", resp.text_utf8);
        return Ok(());
    }

    let dir = model_dir.ok_or("--model-dir <DIR> (or --ipc-ring <PATH>) is required")?;

    // Enforce canonical production IPC ring path contract before starting the turn.
    validate_production_ring_path(Path::new(DEFAULT_IPC_RING_PATH))
        .map_err(|e| format!("IPC ring path validation failed: {e}"))?;

    let image = match &image_path {
        Some(p) => Some(load_rgb_image_file(p)?),
        None => None,
    };
    let extra_vis_tokens = image.as_ref().map_or(0, |img| {
        let mh = img.height.div_ceil(32).max(1);
        let mw = img.width.div_ceil(32).max(1);
        mh.saturating_mul(mw).saturating_add(8)
    });
    let max_seq_len = checked_cli_max_seq_len(prompt_text.len() + extra_vis_tokens, max_tokens)?;
    let mut engine = HeterogeneousInferenceEngine::load(&dir, prefer_sim, max_seq_len)?;
    let hdr = *engine.header();
    let hot_e = engine.hot_experts_in_layer(0);
    let gpu_upload_mib = engine.gpu_upload_bytes() as f64 / (1024.0 * 1024.0);
    let host_tail_embed_mib = engine.host_tail_embed_bytes() as f64 / (1024.0 * 1024.0);

    if let Some(img) = image {
        let report = engine.run_multimodal_prompt_turn(
            None,
            &prompt_text,
            Some(&img),
            max_tokens,
            0.0,
            tainted,
        )?;
        println!(
            "saebyeokctl chat complete (format=DHHOT002+DHVIS001, backend={}, cold_simd={}, vision_tokens={})",
            cortex_backend_name(report.backend_kind),
            simd_backend_name(report.cold_simd_backend),
            report.vision_tokens_injected
        );
        println!(
            "  tokens_generated   : {} (reflection_turns={}, tainted={})",
            report.generated_tokens, report.reflection_turns, tainted
        );
        println!("  response_utf8      : {}", report.response_text);
        return Ok(());
    }

    let mut ring = IpcRing::new(8);

    let prompt_pkt = IpcPromptPacket {
        request_id: 1,
        max_new_tokens: max_new_tokens_u16,
        temperature_milli: 0,
        tainted,
        prompt_utf8: prompt_text,
    };

    let pid = std::process::id();
    let ticket = submit_prompt_over_ipc_ring(&mut ring, &prompt_pkt, 1, pid, 1, 1_000)?;
    let (resp, report) = serve_ipc_ring_turn(&mut engine, &mut ring, ticket.slot_idx, None, 2_000)?;

    println!(
        "saebyeokctl chat complete (format=DHHOT002, ipc_ring={}, request_id={}, backend={}, cold_simd={})",
        DEFAULT_IPC_RING_PATH,
        resp.request_id,
        cortex_backend_name(report.backend_kind),
        simd_backend_name(report.cold_simd_backend)
    );
    println!(
        "  model_topology     : L={} H={} E={}(hot={}, top_k={}) GQA={}/{}x{}(rot={}) Delta={}/{}x{}(conv={}) vram_upload={gpu_upload_mib:.2}MiB host_embed={host_tail_embed_mib:.2}MiB",
        hdr.num_layers,
        hdr.hidden_dim,
        hdr.experts_per_layer,
        hot_e,
        hdr.active_top_k,
        hdr.num_heads,
        hdr.num_kv_heads,
        hdr.head_dim,
        hdr.rotary_dim,
        hdr.delta_num_k_heads,
        hdr.delta_num_v_heads,
        hdr.delta_head_dim,
        hdr.conv_kernel_dim
    );
    println!(
        "  tokens_generated   : {} (reflection_turns={}, tainted={})",
        resp.tokens_generated, resp.reflection_turns, resp.tainted
    );
    println!(
        "  timing             : prefill_ms={:.3} decode_ms={:.3} adaptive_lead_layers={}",
        report.prefill_ms, report.decode_ms, report.adaptive_lead_layers
    );
    if let Some(tool) = &resp.tool_call_cmd {
        println!("  tool_call_cmd      : {tool}");
    }
    println!("  response_utf8      : {}", resp.text_utf8);
    Ok(())
}

fn write_json_out_file(path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    fs::write(path, json.as_bytes())
        .map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

fn unix_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn from_hex_16(hex: &str) -> Option<[u8; 16]> {
    let bytes = hex.trim().as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let hi = match chunk[0] {
            b'0'..=b'9' => chunk[0] - b'0',
            b'a'..=b'f' => chunk[0] - b'a' + 10,
            b'A'..=b'F' => chunk[0] - b'A' + 10,
            _ => return None,
        };
        let lo = match chunk[1] {
            b'0'..=b'9' => chunk[1] - b'0',
            b'a'..=b'f' => chunk[1] - b'a' + 10,
            b'A'..=b'F' => chunk[1] - b'A' + 10,
            _ => return None,
        };
        out[idx] = (hi << 4) | lo;
    }
    Some(out)
}

fn load_operator_hmac_key(hmac_key_file: Option<&Path>) -> Result<[u8; 32], String> {
    let key_file = hmac_key_file
        .ok_or_else(|| "--hmac-key-file <0600 PATH> is required to sign challenges".to_owned())?;
    load_hmac_key_file_strict(key_file).map_err(|e| e.to_string())
}

fn parse_approve_action_cmd(raw: &str) -> Result<ActionPacket, String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("mutate:") {
        let mut parts = rest.splitn(2, ':');
        let rel_path = parts
            .next()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "mutate:<rel_path>:<content> requires a non-empty relative path".to_owned())?;
        let content = parts.next().unwrap_or("");
        let pkt = ActionPacket::MutateFiles {
            ops: vec![FileMutationOp::WriteFile {
                rel_path: rel_path.to_owned(),
                contents: content.as_bytes().to_vec(),
                mode: Some(0o644),
            }],
        };
        pkt.validate_syntax().map_err(|e| e.to_string())?;
        return Ok(pkt);
    }
    if let Some(rest) = trimmed.strip_prefix("gui-shared:") {
        let parts: Vec<&str> = rest.split(':').collect();
        if parts.len() < 2 {
            return Err(
                "gui-shared:<display>:<release-all|pointer-move:x:y|button-click:btn:x:y|key-tap:kc>"
                    .to_owned(),
            );
        }
        let disp = parts[0];
        let op = match parts[1] {
            "release-all" => BoundedGuiOp::ReleaseAll,
            "pointer-move" if parts.len() == 4 => BoundedGuiOp::PointerMove {
                x_px: parts[2]
                    .parse::<u16>()
                    .map_err(|e| format!("invalid x '{}': {e}", parts[2]))?,
                y_px: parts[3]
                    .parse::<u16>()
                    .map_err(|e| format!("invalid y '{}': {e}", parts[3]))?,
            },
            "button-click" if parts.len() == 5 => BoundedGuiOp::ButtonClick {
                button: parts[2]
                    .parse::<u8>()
                    .map_err(|e| format!("invalid button '{}': {e}", parts[2]))?,
                x_px: parts[3]
                    .parse::<u16>()
                    .map_err(|e| format!("invalid x '{}': {e}", parts[3]))?,
                y_px: parts[4]
                    .parse::<u16>()
                    .map_err(|e| format!("invalid y '{}': {e}", parts[4]))?,
            },
            "key-tap" if parts.len() == 3 => BoundedGuiOp::KeyTap {
                keycode: parts[2]
                    .parse::<u16>()
                    .map_err(|e| format!("invalid keycode '{}': {e}", parts[2]))?,
            },
            other => return Err(format!("invalid gui-shared op '{other}'")),
        };
        let spec = GuiMotorSpec::shared_primary(disp, vec![op], DEFAULT_HOLDOFF_COOLDOWN_MS);
        let pkt = ActionPacket::GuiMotorAct { spec };
        pkt.validate_syntax().map_err(|e| e.to_string())?;
        return Ok(pkt);
    }
    let spec = parse_safe_exec_request(trimmed).map_err(|e| e.to_string())?;
    Ok(ActionPacket::ExecDirectSpec { spec })
}

fn format_gate_outcome_summary(outcome: &GateOutcome) -> String {
    match outcome {
        GateOutcome::TelemetryAllowed { summary } => format!("TelemetryAllowed({summary})"),
        GateOutcome::ScratchWritten {
            rel_path,
            bytes_written,
        } => format!("ScratchWritten(rel_path={rel_path},bytes={bytes_written})"),
        GateOutcome::TxCommitted(rec) => {
            format!(
                "TxCommitted(tx_id={},snapshot_id={},files={})",
                rec.tx_id, rec.snapshot_id, rec.mutated_count
            )
        }
        GateOutcome::ExecCompleted(out) => format!("ExecCompleted(exit_code={})", out.exit_code),
        GateOutcome::DbusDispatched { unit } => format!("DbusDispatched(unit={unit})"),
        GateOutcome::AtSpiReturnedTainted { app_id, .. } => {
            format!("AtSpiReturnedTainted(app_id={app_id})")
        }
        GateOutcome::ExternalSendAuthorized { endpoint } => {
            format!("ExternalSendAuthorized(endpoint={endpoint})")
        }
        GateOutcome::GuiMotorExecuted(r) => format!(
            "GuiMotorExecuted(seat={},ops={},ops_simulated={},simulated={},preempted={})",
            r.seat_id, r.ops_executed, r.ops_simulated, r.simulated, r.preempted
        ),
    }
}

fn cmd_gate_approve(args: &[String]) -> Result<(), String> {
    let mut approve_sock: Option<PathBuf> = None;
    let mut hmac_key_file: Option<PathBuf> = None;
    let mut list_mode = false;
    let mut nonce_hex: Option<String> = None;
    let mut session_id: Option<String> = None;
    let mut action_cmd: Option<String> = None;
    let mut mutate_file: Option<String> = None;
    let mut mutate_content: String = String::new();
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--approve-sock" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--approve-sock requires a socket file path")?;
                approve_sock = Some(PathBuf::from(v));
            }
            "--hmac-key-hex" => {
                return Err(
                    "--hmac-key-hex on CLI argv is forbidden (exposes secret in /proc/<pid>/cmdline); use --hmac-key-file <0600 PATH>"
                        .to_owned(),
                );
            }
            "--hmac-key-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--hmac-key-file requires a file path")?;
                hmac_key_file = Some(PathBuf::from(v));
            }
            "--list" => {
                list_mode = true;
            }
            "--nonce" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--nonce requires a 32-character hex challenge nonce")?;
                nonce_hex = Some(v.clone());
            }
            "--session" => {
                i += 1;
                let v = args.get(i).ok_or("--session requires a session ID")?;
                session_id = Some(v.clone());
            }
            "--action-cmd" => {
                i += 1;
                let v = args.get(i).ok_or("--action-cmd requires a command string")?;
                action_cmd = Some(v.clone());
            }
            "--mutate-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--mutate-file requires a relative sandbox path")?;
                mutate_file = Some(v.clone());
            }
            "--mutate-content" => {
                i += 1;
                let v = args.get(i).ok_or("--mutate-content requires text")?;
                mutate_content = v.clone();
            }
            "--now-ms" => {
                return Err(
                    "--now-ms timestamp override is forbidden in production gate-approve"
                        .to_owned(),
                );
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("--json-out requires a file path")?;
                json_out = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown gate-approve option '{other}'")),
        }
        i += 1;
    }

    let sock_path = approve_sock.unwrap_or_else(|| PathBuf::from(APPROVE_SOCK_PATH));
    if list_mode && nonce_hex.is_some() {
        return Err("specify either --list or --nonce <32HEX>, not both".to_owned());
    }
    if !list_mode && nonce_hex.is_none() {
        return Err("specify either --list or --nonce <32HEX> --session <ID>".to_owned());
    }

    // Exclusively bind the privileged operator approve.sock channel (rejects agent.sock fail-closed).
    let mut client = GateSocketClient::connect_approve(&sock_path, Duration::from_secs(5))?;

    if list_mode {
        let items = client.list_pending_challenges()?;
        let items_json = items
            .iter()
            .map(|p| {
                format!(
                    "{{\"session_id\":{},\"nonce\":{},\"action_sha256\":{},\"expires_mono_ms\":{},\"consumed\":{}}}",
                    json_escape_str(&p.session_id),
                    json_escape_str(&to_hex(&p.challenge_nonce)),
                    json_escape_str(&to_hex(&p.action_sha256)),
                    p.expires_mono_ms,
                    p.consumed,
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            "{{\n\
             \x20 \"status\": \"ok\",\n\
             \x20 \"mode\": \"list\",\n\
             \x20 \"approve_sock\": {},\n\
             \x20 \"pending_count\": {},\n\
             \x20 \"challenges\": [{}]\n\
             }}\n",
            json_escape_str(&sock_path.to_string_lossy()),
            items.len(),
            items_json,
        );
        print!("{json}");
        if let Some(path) = json_out {
            write_json_out_file(&path, &json)?;
            println!("  json_out           : {}", path.display());
        }
        return Ok(());
    }

    let nonce_str = nonce_hex.expect("checked above");
    let nonce_bytes = from_hex_16(&nonce_str)
        .ok_or_else(|| "--nonce must be exactly 32 hex characters (16 bytes)".to_owned())?;
    let sess = session_id.ok_or("--session <ID> is required with --nonce")?;
    let key = load_operator_hmac_key(hmac_key_file.as_deref())?;

    let packet = if let Some(ref cmd) = action_cmd {
        parse_approve_action_cmd(cmd)?
    } else if let Some(ref rel_path) = mutate_file {
        let pkt = ActionPacket::MutateFiles {
            ops: vec![FileMutationOp::WriteFile {
                rel_path: rel_path.clone(),
                contents: mutate_content.into_bytes(),
                mode: Some(0o644),
            }],
        };
        pkt.validate_syntax().map_err(|e| e.to_string())?;
        pkt
    } else {
        return Err(
            "--action-cmd \"<SAFE_CMD>\" (or --mutate-file <REL_PATH>) is required with --nonce"
                .to_owned(),
        );
    };

    let pending_list = client.list_pending_challenges()?;
    let pending = pending_list
        .into_iter()
        .find(|p| p.challenge_nonce == nonce_bytes && p.session_id == sess && !p.consumed)
        .ok_or_else(|| {
            format!(
                "no active pending challenge matching nonce='{}' session='{}' (unknown or already consumed)",
                nonce_str.trim(),
                sess
            )
        })?;

    let approve_ch = ApproveChannel::new(sock_path.to_string_lossy().into_owned(), key)
        .map_err(|e| e.to_string())?;
    let token = approve_ch.sign_challenge(&pending);
    let now_ms = unix_epoch_ms();
    let outcome = client.approve_and_submit(&sess, packet, token, now_ms)?;
    let outcome_summary = format_gate_outcome_summary(&outcome);

    let json = format!(
        "{{\n\
         \x20 \"status\": \"ok\",\n\
         \x20 \"mode\": \"approved\",\n\
         \x20 \"approve_sock\": {},\n\
         \x20 \"session_id\": {},\n\
         \x20 \"nonce\": {},\n\
         \x20 \"action_sha256\": {},\n\
         \x20 \"outcome\": {}\n\
         }}\n",
        json_escape_str(&sock_path.to_string_lossy()),
        json_escape_str(&sess),
        json_escape_str(&to_hex(&pending.challenge_nonce)),
        json_escape_str(&to_hex(&pending.action_sha256)),
        json_escape_str(&outcome_summary),
    );
    print!("{json}");
    if let Some(path) = json_out {
        write_json_out_file(&path, &json)?;
        println!("  json_out           : {}", path.display());
    }
    Ok(())
}

fn cmd_gate_status(args: &[String]) -> Result<(), String> {
    let mut gate_sock: Option<PathBuf> = None;
    let mut ipc_ring: Option<PathBuf> = None;
    let mut sim = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gate-sock" => {
                i += 1;
                let v = args.get(i).ok_or("--gate-sock requires a socket path")?;
                gate_sock = Some(PathBuf::from(v));
            }
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a file path")?;
                ipc_ring = Some(PathBuf::from(v));
            }
            "--sim" => {
                sim = true;
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("--json-out requires a file path")?;
                json_out = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown gate-status option '{other}'")),
        }
        i += 1;
    }

    if let Some(sock_path) = gate_sock {
        let mut client = GateSocketClient::connect_agent(&sock_path, Duration::from_secs(5))?;
        let status_json = client.ping_status()?;
        println!("{status_json}");
        if let Some(path) = json_out {
            write_json_out_file(&path, &format!("{status_json}\n"))?;
            println!("  json_out           : {}", path.display());
        }
        return Ok(());
    }

    let default_ring = PathBuf::from(DEFAULT_IPC_RING_PATH);
    let live_ring = if let Some(explicit) = ipc_ring {
        Some(explicit)
    } else if !sim && default_ring.exists() {
        Some(default_ring)
    } else {
        None
    };

    if let Some(ring_path) = live_ring {
        let pkt = IpcControlPacket {
            op: IpcControlOp::MotorReflexStatus,
            request_id: 5,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        };
        let (resp, rtt_ms) = send_control_over_shared_ipc(&ring_path, &pkt, Duration::from_secs(5))?;
        println!(
            "saebyeokctl gate-status ok (mode=resident-ipc, ipc_ring={}, ipc_rtt_ms={:.3})",
            ring_path.display(),
            rtt_ms
        );
        println!("{}", resp.text_utf8);
        if let Some(path) = json_out {
            write_json_out_file(&path, &format!("{}\n", resp.text_utf8))?;
            println!("  json_out           : {}", path.display());
        }
        return Ok(());
    }

    // Standalone / --sim deterministic self-verification of seat isolation, < 10 ms evdev yield,
    // physical socket separation, and < 240 ms TxJournal rollback SLA.
    let virt_dec =
        evaluate_motor_reflex_step(MotorSurfaceMode::VirtWayland, false, 2.0, 1200.0, 0, 120.0);
    let self_dec =
        evaluate_motor_reflex_step(MotorSurfaceMode::SharedPrimary, true, 1.0, 1200.0, 1, 120.0);
    let human_yield =
        evaluate_motor_reflex_step(MotorSurfaceMode::SharedPrimary, false, 1.5, 1200.0, 2, 120.0);
    let virtual_self_filter_ok = is_saebyeok_virtual_self_device(
        LINUX_BUS_VIRTUAL,
        SAEBYEOK_VIRTUAL_INPUT_VID,
        SAEBYEOK_VIRTUAL_INPUT_PID,
    ) && !is_saebyeok_virtual_self_device(0x0003, 0x046D, 0xC52B);
    let rb_dec = evaluate_metacognitive_rollback(1, 0.42, 0.25, 0.82, 0.15, 18.0);
    let all_ok = virt_dec.allow_actuation
        && !virt_dec.seat0_interference
        && self_dec.allow_actuation
        && !human_yield.allow_actuation
        && human_yield.yield_active
        && human_yield.emit_all_keys_up
        && human_yield.within_10ms_sla
        && virtual_self_filter_ok
        && rb_dec.trigger_rollback
        && rb_dec.within_240ms_sla
        && rb_dec.emit_sleep_episode;
    if !all_ok {
        return Err("gate-status self-verification failed".to_owned());
    }

    let vid_pid = format!(
        "0x{:04X}:0x{:04X}",
        SAEBYEOK_VIRTUAL_INPUT_VID, SAEBYEOK_VIRTUAL_INPUT_PID
    );
    let json = format!(
        "{{\n\
         \x20 \"status\": \"ok\",\n\
         \x20 \"mode\": {},\n\
         \x20 \"default_surface\": \"VirtWayland\",\n\
         \x20 \"virtual_seat\": \"seat_saebyeok\",\n\
         \x20 \"virtual_input_id\": {},\n\
         \x20 \"virtual_self_filter_ok\": {},\n\
         \x20 \"virt_wayland_allow\": {},\n\
         \x20 \"virt_wayland_seat0_interference\": {},\n\
         \x20 \"shared_primary_self_allow\": {},\n\
         \x20 \"shared_primary_human_yield\": {},\n\
         \x20 \"shared_primary_all_keys_up\": {},\n\
         \x20 \"preempt_ms\": {:.4},\n\
         \x20 \"within_10ms_sla\": {},\n\
         \x20 \"agent_sock\": {},\n\
         \x20 \"approve_sock\": {},\n\
         \x20 \"rollback_sla_ms\": {:.1},\n\
         \x20 \"rollback_within_240ms_sla\": {},\n\
         \x20 \"kv_drift\": 0.0\n\
         }}\n",
        json_escape_str(if sim { "sim" } else { "standalone" }),
        json_escape_str(&vid_pid),
        virtual_self_filter_ok,
        virt_dec.allow_actuation,
        virt_dec.seat0_interference,
        self_dec.allow_actuation,
        human_yield.yield_active,
        human_yield.emit_all_keys_up,
        human_yield.preempt_total_ms,
        human_yield.within_10ms_sla,
        json_escape_str(AGENT_SOCK_PATH),
        json_escape_str(APPROVE_SOCK_PATH),
        ROLLBACK_SLA_MS,
        rb_dec.within_240ms_sla,
    );
    print!("{json}");
    if let Some(path) = json_out {
        write_json_out_file(&path, &json)?;
        println!("  json_out           : {}", path.display());
    }
    Ok(())
}

fn cmd_motor_act(args: &[String]) -> Result<(), String> {
    let mut gate_sock: Option<PathBuf> = None;
    let mut approve_sock: Option<PathBuf> = None;
    let mut inject_evdev = false;
    let mut wayland_display: Option<String> = None;
    let mut session_id = "saebyeokctl-motor-act".to_owned();
    let mut holdoff_ms: u64 = DEFAULT_HOLDOFF_COOLDOWN_MS;
    let mut surface_str: Option<String> = None;
    let mut op_str: Option<String> = None;
    let mut x_px: u16 = 0;
    let mut y_px: u16 = 0;
    let mut button: u8 = 1;
    let mut keycode: u16 = 0;
    let mut has_keycode = false;
    let mut human_evdev_ms: f64 = 10_000.0;
    let mut virtual_self = false;
    let mut sim = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gate-sock" => {
                i += 1;
                let v = args.get(i).ok_or("--gate-sock requires a socket path")?;
                gate_sock = Some(PathBuf::from(v));
            }
            "--approve-sock" => {
                i += 1;
                let v = args.get(i).ok_or("--approve-sock requires a socket path")?;
                approve_sock = Some(PathBuf::from(v));
            }
            "--inject-evdev" => {
                inject_evdev = true;
            }
            "--wayland-display" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--wayland-display requires a display name")?;
                wayland_display = Some(v.clone());
            }
            "--session" => {
                i += 1;
                let v = args.get(i).ok_or("--session requires a session ID")?;
                session_id = v.clone();
            }
            "--holdoff-ms" => {
                i += 1;
                let v = args.get(i).ok_or("--holdoff-ms requires milliseconds")?;
                holdoff_ms = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --holdoff-ms '{v}': {e}"))?;
            }
            "--surface" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--surface requires virt-wayland or shared-primary")?;
                surface_str = Some(v.clone());
            }
            "--op" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--op requires release-all|pointer-move|button-click|key-tap")?;
                op_str = Some(v.clone());
            }
            "--x" => {
                i += 1;
                let v = args.get(i).ok_or("--x requires a u16 pixel coordinate")?;
                x_px = v
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --x '{v}': {e}"))?;
            }
            "--y" => {
                i += 1;
                let v = args.get(i).ok_or("--y requires a u16 pixel coordinate")?;
                y_px = v
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --y '{v}': {e}"))?;
            }
            "--button" => {
                i += 1;
                let v = args.get(i).ok_or("--button requires a u8 button id (1..=3)")?;
                button = v
                    .parse::<u8>()
                    .map_err(|e| format!("invalid --button '{v}': {e}"))?;
            }
            "--keycode" => {
                i += 1;
                let v = args.get(i).ok_or("--keycode requires a u16 Linux keycode")?;
                keycode = v
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --keycode '{v}': {e}"))?;
                has_keycode = true;
            }
            "--human-evdev-ms" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--human-evdev-ms requires a float duration in ms")?;
                human_evdev_ms = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --human-evdev-ms '{v}': {e}"))?;
            }
            "--virtual-self" => {
                virtual_self = true;
            }
            "--sim" => {
                sim = true;
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("--json-out requires a file path")?;
                json_out = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown motor-act option '{other}'")),
        }
        i += 1;
    }

    let surface_label = surface_str
        .as_deref()
        .ok_or("--surface <virt-wayland|shared-primary> is required")?;
    let surface_mode = match surface_label {
        "virt-wayland" => MotorSurfaceMode::VirtWayland,
        "shared-primary" => MotorSurfaceMode::SharedPrimary,
        other => {
            return Err(format!(
                "invalid --surface '{other}' (expected virt-wayland or shared-primary)"
            ));
        }
    };

    let op_label = op_str
        .as_deref()
        .ok_or("--op <release-all|pointer-move|button-click|key-tap> is required")?;
    let gui_op = match op_label {
        "release-all" => BoundedGuiOp::ReleaseAll,
        "pointer-move" => BoundedGuiOp::PointerMove { x_px, y_px },
        "button-click" => BoundedGuiOp::ButtonClick { button, x_px, y_px },
        "key-tap" => {
            if !has_keycode {
                return Err("--op key-tap requires --keycode <U16>".to_owned());
            }
            BoundedGuiOp::KeyTap { keycode }
        }
        other => {
            return Err(format!(
                "invalid --op '{other}' (expected release-all|pointer-move|button-click|key-tap)"
            ));
        }
    };

    if !gui_op.is_valid() {
        return Err(format!(
            "BoundedGuiOp validation failed fail-closed for {gui_op:?} (coords <= 16384, button 1..=3, keycode 1..=248 excluding 99/116/142)"
        ));
    }

    if let Some(sock_path) = gate_sock {
        #[cfg(not(feature = "desktop-motor"))]
        {
            let _ = (sock_path, approve_sock, inject_evdev, wayland_display, holdoff_ms, session_id);
            return Err(
                "FEATURE_DISABLED: desktop-motor feature is disabled in this headless saebyeokctl build"
                    .to_owned(),
            );
        }
        #[cfg(feature = "desktop-motor")]
        {
        let spec = match surface_mode {
            MotorSurfaceMode::VirtWayland => GuiMotorSpec::virt_wayland(
                wayland_display
                    .as_deref()
                    .unwrap_or(DEFAULT_VIRT_WAYLAND_DISPLAY),
                vec![gui_op],
            ),
            MotorSurfaceMode::SharedPrimary => GuiMotorSpec::shared_primary(
                wayland_display.as_deref().unwrap_or("wayland-0"),
                vec![gui_op],
                holdoff_ms,
            ),
        };
        spec.validate().map_err(|e| e.to_string())?;

        let mut client = GateSocketClient::connect_agent(&sock_path, Duration::from_secs(5))?;
        let now_ms = unix_epoch_ms();
        let mut evdev_preempted = false;
        if inject_evdev {
            let ev = if virtual_self {
                EvdevInputEvent::saebyeok_virtual_self(now_ms, 120)
            } else {
                EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, now_ms, 140)
            };
            let resolved_approve_sock = approve_sock.unwrap_or_else(|| {
                let sibling = sock_path.with_file_name("approve.sock");
                if sibling.exists() {
                    sibling
                } else {
                    PathBuf::from(APPROVE_SOCK_PATH)
                }
            });
            let mut approve_client =
                GateSocketClient::connect_approve(&resolved_approve_sock, Duration::from_secs(5))?;
            let prec = approve_client.inject_physical_evdev(ev)?;
            evdev_preempted = prec.preempted;
        }
        let outcome = client.submit_action(
            &session_id,
            ActionPacket::GuiMotorAct { spec },
            None,
            now_ms.saturating_add(1),
        )?;
        let receipt = match outcome {
            GateOutcome::GuiMotorExecuted(r) => r,
            other => return Err(format!("unexpected GuiMotorAct outcome: {other:?}")),
        };
        let json = format!(
            "{{\n\
             \x20 \"status\": \"ok\",\n\
             \x20 \"mode\": \"live-gate-sock\",\n\
             \x20 \"gate_sock\": {},\n\
             \x20 \"surface\": {},\n\
             \x20 \"op\": {},\n\
             \x20 \"wayland_display\": {},\n\
             \x20 \"seat_id\": {},\n\
             \x20 \"ops_executed\": {},\n\
             \x20 \"ops_simulated\": {},\n\
             \x20 \"simulated\": {},\n\
             \x20 \"preempted\": {},\n\
             \x20 \"release_all_emitted\": {},\n\
             \x20 \"stuck_keys\": {},\n\
             \x20 \"seat0_uinput_accessed\": {},\n\
             \x20 \"seat0_interference\": {},\n\
             \x20 \"holdoff_until_mono_ms\": {},\n\
             \x20 \"preempt_total_us\": {},\n\
             \x20 \"preempt_total_ms\": {:.4},\n\
             \x20 \"within_10ms_sla\": {},\n\
             \x20 \"evdev_injected\": {},\n\
             \x20 \"evdev_preempted\": {}\n\
             }}\n",
            json_escape_str(&sock_path.to_string_lossy()),
            json_escape_str(surface_label),
            json_escape_str(op_label),
            json_escape_str(&receipt.wayland_display),
            json_escape_str(&receipt.seat_id),
            receipt.ops_executed,
            receipt.ops_simulated,
            receipt.simulated,
            receipt.preempted,
            receipt.release_all_emitted,
            receipt.stuck_keys,
            receipt.seat0_uinput_accessed,
            receipt.seat0_interference,
            receipt.holdoff_until_mono_ms,
            receipt.preempt_total_us,
            receipt.preempt_total_ms(),
            receipt.within_10ms_sla,
            inject_evdev,
            evdev_preempted,
        );
        print!("{json}");
        if let Some(path) = json_out {
            write_json_out_file(&path, &json)?;
            println!("  json_out           : {}", path.display());
        }
        return Ok(());
        }
    }

    let pressed_keys = match gui_op {
        BoundedGuiOp::ReleaseAll => 0,
        BoundedGuiOp::PointerMove { .. } => 1,
        BoundedGuiOp::ButtonClick { .. } | BoundedGuiOp::KeyTap { .. } => 2,
    };
    let dec = evaluate_motor_reflex_step(
        surface_mode,
        virtual_self,
        human_evdev_ms,
        1200.0,
        pressed_keys,
        120.0,
    );

    let json = format!(
        "{{\n\
         \x20 \"status\": \"ok\",\n\
         \x20 \"surface\": {},\n\
         \x20 \"op\": {},\n\
         \x20 \"virtual_self\": {},\n\
         \x20 \"sim\": {},\n\
         \x20 \"allow_actuation\": {},\n\
         \x20 \"yield_active\": {},\n\
         \x20 \"emit_all_keys_up\": {},\n\
         \x20 \"preempt_total_ms\": {:.4},\n\
         \x20 \"within_10ms_sla\": {},\n\
         \x20 \"seat0_interference\": {}\n\
         }}\n",
        json_escape_str(surface_label),
        json_escape_str(op_label),
        virtual_self,
        sim,
        dec.allow_actuation,
        dec.yield_active,
        dec.emit_all_keys_up,
        dec.preempt_total_ms,
        dec.within_10ms_sla,
        dec.seat0_interference,
    );
    print!("{json}");
    if let Some(path) = json_out {
        write_json_out_file(&path, &json)?;
        println!("  json_out           : {}", path.display());
    }
    Ok(())
}

fn cmd_sleep_distill(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut ipc_ring: Option<PathBuf> = None;
    let mut sim = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--model-dir requires a directory path")?;
                model_dir = Some(PathBuf::from(v));
            }
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a file path")?;
                ipc_ring = Some(PathBuf::from(v));
            }
            "--sim" => {
                sim = true;
            }
            "--json-out" => {
                i += 1;
                let v = args.get(i).ok_or("--json-out requires a file path")?;
                json_out = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown sleep-distill option '{other}'")),
        }
        i += 1;
    }

    if model_dir.is_none() {
        if let Some(ring_path) = ipc_ring {
            let pkt = IpcControlPacket {
                op: IpcControlOp::SleepDistill,
                request_id: 6,
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted: false,
                use_sensory_ring: false,
                prompt_utf8: "saebyeokctl-sleep-distill".to_owned(),
                image_path_utf8: String::new(),
            };
            let (resp, rtt_ms) =
                send_control_over_shared_ipc(&ring_path, &pkt, Duration::from_secs(30))?;
            println!(
                "saebyeokctl sleep-distill ok (mode=resident-ipc, ipc_ring={}, ipc_rtt_ms={:.3})",
                ring_path.display(),
                rtt_ms
            );
            println!("{}", resp.text_utf8);
            if let Some(path) = json_out {
                write_json_out_file(&path, &format!("{}\n", resp.text_utf8))?;
                println!("  json_out           : {}", path.display());
            }
            return Ok(());
        }
    }

    let mut _temp_guard: Option<DemoTempGuard> = None;
    let target_model_dir = match model_dir {
        Some(dir) => dir,
        None if sim => {
            let base = env::temp_dir().join(format!(
                "saebyeokctl_sleep_sim_{}_{}",
                std::process::id(),
                unix_epoch_ms()
            ));
            let _ = fs::remove_dir_all(&base);
            fs::create_dir_all(&base).map_err(|e| e.to_string())?;
            let fix_dir = base.join("st_4l");
            let out_dir = base.join("model_4l");
            let _ = emit_deterministic_4l_fixture(&fix_dir)?;
            let _ = convert_safetensors_to_saebyeok(&fix_dir, &out_dir, 0.5)?;
            _temp_guard = Some(DemoTempGuard(base));
            out_dir
        }
        None => {
            return Err("--model-dir <DIR>, --ipc-ring <PATH>, or --sim is required".to_owned());
        }
    };

    let hot_path = resolve_model_file(&target_model_dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME);
    let slab_path =
        resolve_model_file(&target_model_dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME);
    let hot_sha_before = model_pin::sha256_file_streaming(&hot_path)?;
    let slab_sha_before = model_pin::sha256_file_streaming(&slab_path)?;

    let mut engine = HeterogeneousInferenceEngine::load(&target_model_dir, sim, 128)?;
    let num_layers = u32::from(engine.header().num_layers);
    let hidden_dim = engine.header().hidden_dim;
    let rank = match engine.sleep_generation() {
        Some(g) => g.header().rank,
        None => DEFAULT_SLEEP_MICRO_RANK.min(hidden_dim).max(1),
    };
    let max_slots = match engine.sleep_generation() {
        Some(g) => g.header().max_slots,
        None => MAX_SLEEP_MICRO_EXPERTS,
    };

    // Baseline token step to capture exact pre-sleep final-layer `post_norm` for bit-exact KV drift check.
    let _ = engine.forward_token_logits(0)?;
    let baseline_post_norm = engine.last_final_post_norm().to_vec();

    // Build an orthogonal anchor hidden vector so conformal calibration guarantees 0.0 anchor interference.
    let h_len = hidden_dim as usize;
    let mut anchor_h = vec![0.0f32; h_len];
    anchor_h[0] = 1.0;
    let dot_ba: f64 = baseline_post_norm
        .iter()
        .zip(anchor_h.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let norm_b_sq: f64 = baseline_post_norm
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .max(1e-8);
    for idx in 0..h_len {
        anchor_h[idx] -= ((dot_ba / norm_b_sq) * f64::from(baseline_post_norm[idx])) as f32;
    }

    let mut coord = ClosedLoopSleepCoordinator::new(
        &target_model_dir,
        num_layers,
        hidden_dim,
        rank,
        max_slots,
    )?;
    coord.record_anchor_hidden(&anchor_h);

    let rep = coord
        .consolidate_queued_episodes(&mut engine, None, true, Some("saebyeokctl-sleep-distill"))?
        .ok_or_else(|| "sleep consolidation produced no generation".to_owned())?;

    // Re-open & validate committed Gen A/B companion file on disk via validate_sleep_bank_image.
    let sleep_path = resolve_model_file(
        &target_model_dir,
        DEFAULT_SLEEP_BANK_FILENAME,
        LEGACY_SLEEP_BANK_FILENAME,
    );
    let recovered = SleepBankAbFile::open_or_recover(&sleep_path, Some(num_layers), Some(hidden_dim))
        .map_err(|e| format!("DHSLEEP1 post-commit verification failed: {e}"))?;
    let raw_sleep = fs::read(&sleep_path)
        .map_err(|e| format!("failed to read '{}': {e}", sleep_path.display()))?;
    let gen_off = recovered.active_gen().byte_offset(recovered.geometry()) as usize;
    let _ = validate_sleep_bank_image(&raw_sleep[gen_off..])
        .map_err(|e| format!("validate_sleep_bank_image failed: {e}"))?;

    // Re-run token 0 and verify bit-exact 0.0 L1..LN KV / DeltaNet drift + immutable base checkpoints.
    engine.reset_turn_state()?;
    let _ = engine.forward_token_logits(0)?;
    let post_sleep_post_norm = engine.last_final_post_norm();
    let kv_drift = baseline_post_norm
        .iter()
        .zip(post_sleep_post_norm.iter())
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .fold(0.0_f64, f64::max);
    let hot_sha_after = model_pin::sha256_file_streaming(&hot_path)?;
    let slab_sha_after = model_pin::sha256_file_streaming(&slab_path)?;
    let immutable_base_verified = hot_sha_before == hot_sha_after && slab_sha_before == slab_sha_after;
    if !immutable_base_verified {
        return Err("base checkpoint immutability invariant violated!".to_owned());
    }
    if kv_drift != 0.0 {
        return Err(format!("non-zero KV/DeltaNet drift detected: {kv_drift}"));
    }

    let json = format!(
        "{{\n\
         \x20 \"status\": \"ok\",\n\
         \x20 \"mode\": {},\n\
         \x20 \"generation_epoch\": {},\n\
         \x20 \"active_gen\": {},\n\
         \x20 \"active_slots\": {},\n\
         \x20 \"target_layer_idx\": {},\n\
         \x20 \"model_num_layers\": {},\n\
         \x20 \"committed_bytes\": {},\n\
         \x20 \"extents_written\": {},\n\
         \x20 \"tbw_used_bytes\": {},\n\
         \x20 \"immutable_base_verified\": {},\n\
         \x20 \"kv_drift\": {:.1},\n\
         \x20 \"anchor_interference\": {:.6}\n\
         }}\n",
        json_escape_str(if sim { "sim" } else { "local" }),
        rep.generation_epoch,
        json_escape_str(rep.active_gen.label()),
        rep.active_slots,
        rep.target_layer_idx,
        rep.model_num_layers,
        rep.committed_bytes,
        rep.extents_written,
        rep.tbw_used_bytes,
        immutable_base_verified,
        kv_drift,
        rep.anchor_interference,
    );
    print!("{json}");
    if let Some(path) = json_out {
        write_json_out_file(&path, &json)?;
        println!("  json_out           : {}", path.display());
    }
    Ok(())
}

fn cmd_import(args: &[String]) -> Result<(), String> {
    let mut input_dir: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut emit_dense_llama: Option<PathBuf> = None;
    let mut emit_dense_gemma: Option<PathBuf> = None;
    let mut emit_qwen4: Option<PathBuf> = None;
    let mut opts = UniversalImportOptions::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                let v = args.get(i).ok_or("--input requires a HuggingFace model directory")?;
                input_dir = Some(PathBuf::from(v));
            }
            "--output" | "--out-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--output requires a destination directory")?;
                output_dir = Some(PathBuf::from(v));
            }
            "--hot-ratio" => {
                i += 1;
                let v = args.get(i).ok_or("--hot-ratio requires a float in [0.0, 1.0]")?;
                opts.hot_expert_ratio = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --hot-ratio '{v}': {e}"))?;
            }
            "--ple-quant" => {
                i += 1;
                let v = args.get(i).ok_or("--ple-quant requires 'nf4' or 'i8'")?;
                opts.ple_quant = match v.to_ascii_lowercase().as_str() {
                    "nf4" | "nf4_g32" => saebyeok_contract::PleQuantKind::Nf4G32,
                    "i8" | "i8rowscale" => saebyeok_contract::PleQuantKind::I8RowScale,
                    other => {
                        return Err(format!(
                            "invalid --ple-quant '{other}' (expected 'nf4' or 'i8')"
                        ))
                    }
                };
            }
            "--emit-fixture-dense-llama" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--emit-fixture-dense-llama requires a directory path")?;
                emit_dense_llama = Some(PathBuf::from(v));
            }
            "--emit-fixture-dense-gemma" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--emit-fixture-dense-gemma requires a directory path")?;
                emit_dense_gemma = Some(PathBuf::from(v));
            }
            "--emit-fixture-qwen4" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--emit-fixture-qwen4 requires a directory path")?;
                emit_qwen4 = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown import option '{other}'")),
        }
        i += 1;
    }

    let out_dir = output_dir.ok_or("--output <OUT_DIR> is required")?;
    let src_dir = if let Some(fix) = emit_dense_llama {
        emit_synthetic_dense_hf_fixture(&fix, false)?;
        fix
    } else if let Some(fix) = emit_dense_gemma {
        emit_synthetic_dense_hf_fixture(&fix, true)?;
        fix
    } else if let Some(fix) = emit_qwen4 {
        emit_synthetic_qwen4_hf_fixture(&fix)?;
        fix
    } else {
        input_dir.ok_or("--input <HF_DIR> is required")?
    };

    let rep = import_huggingface_model(&src_dir, &out_dir, opts)?;
    println!(
        "saebyeokctl import complete (family={}, model_type={}, abi=DHHOT002v{})",
        rep.family.as_str(),
        rep.model_type,
        rep.hot_abi_version,
    );
    println!("  arch_name          : {}", rep.arch_spec.arch_name);
    println!(
        "  topology           : layers={} H={} I={} vocab={} ffn={:?} residual={:?}",
        rep.arch_spec.num_layers,
        rep.arch_spec.hidden_dim,
        rep.arch_spec.intermediate_dim,
        rep.arch_spec.vocab_size,
        rep.arch_spec.ffn_kind,
        rep.arch_spec.residual_kind,
    );
    println!(
        "  model.saebyeok-hot : {} B (gpu_upload={} B, tensors={})",
        rep.hot_file_bytes, rep.hot_gpu_upload_bytes, rep.tensor_count
    );
    if let Some(sb) = rep.slab_file_bytes {
        println!("  model.saebyeok-slab: {sb} B (DHSLAB02)");
    }
    if let Some(pb) = rep.ple_file_bytes {
        println!(
            "  model.saebyeok-ple : {pb} B (DHPLE001, rows={}, shards={})",
            rep.ple_total_rows, rep.ple_shards
        );
    }
    if let Some(vb) = rep.vision_file_bytes {
        println!("  model.saebyeok-vis : {vb} B (DHVIS001)");
    }
    Ok(())
}

fn cmd_serve_openai(args: &[String]) -> Result<(), String> {
    let mut cfg = openai_server::OpenAiServerConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                i += 1;
                cfg.bind_addr = args
                    .get(i)
                    .ok_or("--bind requires HOST:PORT")?
                    .clone();
            }
            "--model-dir" => {
                i += 1;
                cfg.model_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--model-dir requires a directory path")?,
                ));
            }
            "--ipc-ring" => {
                i += 1;
                cfg.ipc_ring_path = Some(PathBuf::from(
                    args.get(i).ok_or("--ipc-ring requires a file path")?,
                ));
            }
            "--backend" => {
                i += 1;
                let v = args.get(i).ok_or("--backend requires 'native' or 'openai'")?;
                cfg.backend_mode = DaemonBackendMode::parse_str(v)?;
            }
            "--openai-endpoint" => {
                i += 1;
                cfg.openai_endpoint = Some(
                    args.get(i)
                        .ok_or("--openai-endpoint requires an http:// URL")?
                        .clone(),
                );
            }
            "--openai-model" => {
                i += 1;
                cfg.openai_model = Some(
                    args.get(i)
                        .ok_or("--openai-model requires a model name")?
                        .clone(),
                );
            }
            "--openai-api-key-env" => {
                i += 1;
                cfg.openai_api_key_env = args
                    .get(i)
                    .ok_or("--openai-api-key-env requires an env var name")?
                    .clone();
            }
            "--sim" => {
                cfg.prefer_sim = true;
            }
            "--max-seq-len" => {
                i += 1;
                let v = args.get(i).ok_or("--max-seq-len requires an integer")?;
                cfg.max_seq_len = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-seq-len '{v}': {e}"))?;
            }
            "--max-requests" => {
                i += 1;
                let v = args.get(i).ok_or("--max-requests requires an integer")?;
                cfg.max_requests = Some(
                    v.parse::<u64>()
                        .map_err(|e| format!("invalid --max-requests '{v}': {e}"))?,
                );
            }
            "--gate-sock" => {
                i += 1;
                cfg.gate_agent_sock = Some(PathBuf::from(
                    args.get(i).ok_or("--gate-sock requires a socket path")?,
                ));
            }
            "--hmac-key-file" => {
                i += 1;
                cfg.hmac_key_file = Some(PathBuf::from(
                    args.get(i).ok_or("--hmac-key-file requires a key file path")?,
                ));
            }
            "--allowed-host" => {
                i += 1;
                cfg.allowed_hosts.push(
                    args.get(i)
                        .ok_or("--allowed-host requires a hostname or host:port")?
                        .clone(),
                );
            }
            "--token-store" => {
                i += 1;
                cfg.token_store_path = Some(PathBuf::from(
                    args.get(i).ok_or("--token-store requires a JSON file path")?,
                ));
            }
            "--models-toml" => {
                i += 1;
                cfg.models_toml_path = Some(PathBuf::from(
                    args.get(i).ok_or("--models-toml requires a TOML file path")?,
                ));
            }
            "--health-hmac-key" => {
                i += 1;
                cfg.health_hmac_key_file = Some(PathBuf::from(
                    args.get(i).ok_or("--health-hmac-key requires a key file path")?,
                ));
            }
            "--sensory-ring" => {
                i += 1;
                cfg.sensory_ring_path = Some(PathBuf::from(
                    args.get(i).ok_or("--sensory-ring requires a ring file path")?,
                ));
            }
            "--ros2-state" => {
                i += 1;
                cfg.ros2_state_path = Some(PathBuf::from(
                    args.get(i).ok_or("--ros2-state requires a JSON file path")?,
                ));
            }
            "--queue-timeout" => {
                i += 1;
                let v = args.get(i).ok_or("--queue-timeout requires seconds")?;
                cfg.queue_timeout_secs = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --queue-timeout '{v}': {e}"))?;
            }
            other => return Err(format!("unknown serve-openai option '{other}'")),
        }
        i += 1;
    }

    let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (addr, served) = openai_server::run_openai_server(&cfg, shutdown)?;
    println!("saebyeokctl serve-openai clean shutdown (addr={addr}, requests_served={served})");
    Ok(())
}

fn cmd_models(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        None | Some("list") => {
            println!("{}", openai_wire::DEFAULT_RESIDENT_MODEL_ID);
            return Ok(());
        }
        Some("pin") => {}
        Some(sub) => {
            return Err(format!(
                "unknown models subcommand '{sub}' (expected 'list' or 'pin')"
            ));
        }
    }
    let mut model_id: Option<String> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut manifest_file: Option<String> = None;
    let mut out_toml: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--id" => {
                i += 1;
                model_id = Some(args.get(i).ok_or("--id requires a model identifier")?.clone());
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--model-dir requires a directory path")?,
                ));
            }
            "--manifest" => {
                i += 1;
                manifest_file = Some(
                    args.get(i)
                        .ok_or("--manifest requires a manifest filename")?
                        .clone(),
                );
            }
            "--out" => {
                i += 1;
                out_toml = Some(PathBuf::from(
                    args.get(i).ok_or("--out requires an output TOML path")?,
                ));
            }
            other => return Err(format!("unknown models pin option '{other}'")),
        }
        i += 1;
    }
    let id = model_id.ok_or("--id <MODEL_ID> is required")?;
    let dir = model_dir.ok_or("--model-dir <DIR> is required")?;
    let (_pinned, toml_block) =
        model_pin::generate_model_pin_toml_entry(&id, &dir, manifest_file.as_deref())?;
    if let Some(out_path) = out_toml {
        let combined = if out_path.exists() {
            let prev = fs::read_to_string(&out_path)
                .map_err(|e| format!("failed to read '{}': {e}", out_path.display()))?;
            let combined = format!("{}\n{}", prev.trim_end(), toml_block);
            let _ = model_pin::ModelPinRegistry::parse_toml(&combined)?;
            combined
        } else {
            let _ = model_pin::ModelPinRegistry::parse_toml(&toml_block)?;
            toml_block.clone()
        };
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&out_path, combined.as_bytes())
            .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(0o600));
        }
        println!("pinned model '{}' into {}", id, out_path.display());
    } else {
        print!("{toml_block}");
    }
    Ok(())
}

fn cmd_token(args: &[String]) -> Result<(), String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err("usage: saebyeokctl token <issue|list|revoke|purge> --store <PATH> [...]".to_owned());
    };
    let mut store_path: Option<PathBuf> = None;
    let mut device: Option<String> = None;
    let mut roles = "infer".to_owned();
    let mut ttl_days: Option<u64> = None;
    let mut revoke_id: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--store" => {
                i += 1;
                store_path = Some(PathBuf::from(
                    args.get(i).ok_or("--store requires a file path")?,
                ));
            }
            "--device" => {
                i += 1;
                device = Some(args.get(i).ok_or("--device requires a device label")?.clone());
            }
            "--roles" | "--scope" => {
                i += 1;
                roles = args.get(i).ok_or("--roles requires a role spec")?.clone();
            }
            "--ttl-days" => {
                i += 1;
                let v = args.get(i).ok_or("--ttl-days requires an integer")?;
                ttl_days = Some(
                    v.parse::<u64>()
                        .map_err(|e| format!("invalid --ttl-days '{v}': {e}"))?,
                );
            }
            "--id" => {
                i += 1;
                revoke_id = Some(args.get(i).ok_or("--id requires an 8-hex token_id")?.clone());
            }
            other => return Err(format!("unknown token option '{other}'")),
        }
        i += 1;
    }

    let path = store_path.ok_or("--store <PATH> is required")?;
    match sub {
        "issue" => {
            let label = device.ok_or("--device <LABEL> is required for token issue")?;
            let mask = saebyeokctl::token_store::RoleMask::parse(&roles)?;
            let store = saebyeokctl::token_store::TokenStore::load_from_file(&path, true)?;
            let now = saebyeokctl::token_store::now_unix_secs();
            let (plaintext, rec) = store.issue_token(&label, mask, ttl_days, now)?;
            println!("token_id={}", rec.token_id);
            println!("device={}", rec.device_label);
            println!("roles={} (mask=0x{:x})", rec.role_mask.format_names(), rec.role_mask.bits());
            println!("token={plaintext}");
            eprintln!("NOTE: Plaintext token shown ONCE. Only its SHA-256 digest is stored on disk.");
            Ok(())
        }
        "list" => {
            let store = saebyeokctl::token_store::TokenStore::load_from_file(&path, false)?;
            let (epoch, recs) = store.list_records()?;
            let now = saebyeokctl::token_store::now_unix_secs();
            println!("auth_epoch={epoch} count={}", recs.len());
            for r in recs {
                let status = if r.revoked_unix_s.is_some() {
                    "revoked"
                } else if r.expires_unix_s.is_some_and(|exp| now >= exp) {
                    "expired"
                } else {
                    "active"
                };
                println!(
                    "  id={} device={} roles={} (0x{:x}) status={}",
                    r.token_id,
                    r.device_label,
                    r.role_mask.format_names(),
                    r.role_mask.bits(),
                    status
                );
            }
            Ok(())
        }
        "revoke" => {
            let id = revoke_id.ok_or("--id <8HEX> is required for token revoke")?;
            let store = saebyeokctl::token_store::TokenStore::load_from_file(&path, false)?;
            let changed = store.revoke_token(&id, saebyeokctl::token_store::now_unix_secs())?;
            if changed {
                println!("revoked token_id={id}");
                Ok(())
            } else {
                Err(format!("token_id '{id}' not found or already revoked"))
            }
        }
        "purge" => {
            let store = saebyeokctl::token_store::TokenStore::load_from_file(&path, false)?;
            let purged = store.purge_inactive_tokens(saebyeokctl::token_store::now_unix_secs())?;
            println!("purged_count={purged}");
            Ok(())
        }
        other => Err(format!(
            "unknown token subcommand '{other}' (expected issue, list, revoke, purge)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checked_cli_max_seq_len_guards() {
        assert_eq!(checked_cli_max_seq_len(10, 8).unwrap(), 256);
        assert_eq!(checked_cli_max_seq_len(300, 16).unwrap(), 380);
        assert!(checked_cli_max_seq_len(10, usize::from(u16::MAX) + 1).is_err());
        assert!(checked_cli_max_seq_len(usize::MAX, 1).is_err());
    }
}
