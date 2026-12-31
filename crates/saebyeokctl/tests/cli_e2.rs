#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_saebyeokctl")
}

#[test]
fn cli_status_doctor_and_tx_demo_succeed() {
    let st = Command::new(bin_path()).arg("status").output().unwrap();
    assert!(st.status.success(), "stderr: {}", String::from_utf8_lossy(&st.stderr));
    let out = String::from_utf8_lossy(&st.stdout);
    assert!(out.contains("Option A Dual-Daemon"));

    let doc = Command::new(bin_path())
        .args(["doctor", "--dry-run"])
        .output()
        .unwrap();
    assert!(doc.status.success(), "stderr: {}", String::from_utf8_lossy(&doc.stderr));
    let doc_out = String::from_utf8_lossy(&doc.stdout);
    assert!(doc_out.contains("phase4_dhsleep1_zero_drift_and_spinal_motor_reflex"));
    assert!(doc_out.contains("ALL 9 CHECKS PASS"));

    let e3_sim = Command::new(bin_path())
        .args(["e3-verify", "--sim"])
        .output()
        .unwrap();
    assert!(
        e3_sim.status.success(),
        "e3-verify --sim stderr: {}",
        String::from_utf8_lossy(&e3_sim.stderr)
    );
    let e3_out = String::from_utf8_lossy(&e3_sim.stdout);
    assert!(e3_out.contains("\"dynamic_24x10kb_manifest_pass\": true"));
    assert!(e3_out.contains("\"raw_odirect_cold_wake_ms\":"));
    assert!(e3_out.contains("\"raw_bytes_written\": 0"));
    assert!(e3_out.contains("\"status\": \"skipped_readonly_default\""));

    // Opt-in --verify-raw-roundtrip MUST fail closed when combined with --sim.
    let e3_bad = Command::new(bin_path())
        .args(["e3-verify", "--sim", "--verify-raw-roundtrip"])
        .output()
        .unwrap();
    assert!(!e3_bad.status.success());
    assert!(
        String::from_utf8_lossy(&e3_bad.stderr).contains("--verify-raw-roundtrip"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&e3_bad.stderr)
    );

    let ver = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    let ver_out = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_out.contains("daehan-saebyeok 2.1.0 (saebyeokctl, acp-1)"),
        "unexpected --version: {ver_out}"
    );

    // Without --sim and without an active resident ring, sensory-off MUST fail closed instead of faking success.
    let kill_no_ring = Command::new(bin_path())
        .arg("sensory-off")
        .env("XDG_RUNTIME_DIR", "/nonexistent_saebyeok_runtime_dir")
        .output()
        .unwrap();
    if !std::path::Path::new("/run/saebyeok/ipc.ring").exists() {
        assert!(
            !kill_no_ring.status.success(),
            "sensory-off without active ring or --sim must return non-zero"
        );
    }

    let kill = Command::new(bin_path())
        .args(["sensory-off", "--sim"])
        .output()
        .unwrap();
    assert!(kill.status.success(), "stderr: {}", String::from_utf8_lossy(&kill.stderr));
    assert!(String::from_utf8_lossy(&kill.stdout).contains("0 disk bytes"));

    let demo = Command::new(bin_path()).arg("tx-demo").output().unwrap();
    assert!(demo.status.success(), "stderr: {}", String::from_utf8_lossy(&demo.stderr));
    assert!(String::from_utf8_lossy(&demo.stdout).contains("PostTxModified OK"));
}

#[test]
fn cli_eval_suite_emits_valid_evidence_forge_jsonl() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("target")
        .join("test_tmp")
        .join(format!("saebyeokctl_eval_{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let _guard = TempDirGuard(out_dir.clone());

    let res = Command::new(bin_path())
        .args([
            "eval-suite",
            "--seeds",
            "2",
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );

    for fname in [
        "h3_psi_contention.jsonl",
        "h4_gate_rollback.jsonl",
        "h5_soak_stability.jsonl",
    ] {
        let content = fs::read_to_string(out_dir.join(fname)).expect("read jsonl");
        let lines: Vec<&str> = content.lines().collect();
        assert!(lines.len() >= 4, "{fname} should have paired arm records");
        for line in lines {
            assert!(line.starts_with('{') && line.ends_with('}'));
            assert!(line.contains("\"run_id\":"));
            assert!(line.contains("\"arm_id\":"));
            assert!(line.contains("\"metrics\":{"));
            assert!(line.contains("\"budget\":{\"compute_units\":"));
            assert!(line.contains("\"split_hashes\":{"));
            assert!(line.contains("\"timestamp\":\""));
        }
    }
    assert!(out_dir.join("eval_summary.json").is_file());
}

#[test]
fn cli_convert_checkpoint_infer_and_chat_e2_roundtrip() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("saebyeokctl_p3a_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    let _guard = TempDirGuard(root.clone());

    let fixture_dir = root.join("st_4l");
    let model_dir = root.join("model_4l");
    let json_path = root.join("infer_sim.json");

    // 1. convert-checkpoint --emit-fixture-4l ... --out-dir ... --hot-ratio 0.5
    let conv = Command::new(bin_path())
        .args([
            "convert-checkpoint",
            "--emit-fixture-4l",
            fixture_dir.to_str().unwrap(),
            "--out-dir",
            model_dir.to_str().unwrap(),
            "--hot-ratio",
            "0.5",
        ])
        .output()
        .unwrap();
    assert!(
        conv.status.success(),
        "convert-checkpoint failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&conv.stdout),
        String::from_utf8_lossy(&conv.stderr)
    );
    let conv_out = String::from_utf8_lossy(&conv.stdout);
    assert!(conv_out.contains("format=DHHOT002+DHSLAB02"));
    assert!(conv_out.contains("num_layers             : 4"));
    assert!(conv_out.contains("hot_experts_per_layer  : 4"));
    assert!(conv_out.contains("cold_experts_per_layer : 4"));
    assert!(conv_out.contains("gqa                    : heads=4 kv_heads=2 head_dim=128 rotary_dim=32"));
    assert!(conv_out.contains("deltanet               : k_heads=4 v_heads=8 head_dim=64 conv_kernel=4"));
    assert!(conv_out.contains("host_tail_embed="));
    assert!(model_dir.join("model.saebyeok-hot").is_file());
    assert!(model_dir.join("model.saebyeok-slab").is_file());
    assert!(model_dir.join("tokenizer.json").is_file());

    // 2. infer --model-dir ... --prompt "안녕 SAEBYEOK" --max-tokens 4 --sim --json-out ...
    let inf = Command::new(bin_path())
        .args([
            "infer",
            "--model-dir",
            model_dir.to_str().unwrap(),
            "--prompt",
            "안녕 SAEBYEOK",
            "--max-tokens",
            "4",
            "--sim",
            "--json-out",
            json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        inf.status.success(),
        "infer failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&inf.stdout),
        String::from_utf8_lossy(&inf.stderr)
    );
    let inf_out = String::from_utf8_lossy(&inf.stdout);
    assert!(inf_out.contains("backend=SimFallback"));
    let json_text = fs::read_to_string(&json_path).expect("read infer json");
    assert!(json_text.contains("\"backend_kind\": \"SimFallback\""));
    assert!(json_text.contains("\"first_token_logits\": ["));

    // 3. chat --model-dir ... --prompt "상태 점검" --max-tokens 4 --sim
    let chat = Command::new(bin_path())
        .args([
            "chat",
            "--model-dir",
            model_dir.to_str().unwrap(),
            "--prompt",
            "상태 점검",
            "--max-tokens",
            "4",
            "--sim",
        ])
        .output()
        .unwrap();
    assert!(
        chat.status.success(),
        "chat failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&chat.stdout),
        String::from_utf8_lossy(&chat.stderr)
    );
    let chat_out = String::from_utf8_lossy(&chat.stdout);
    assert!(chat_out.contains("saebyeokctl chat complete"));
    assert!(chat_out.contains("backend=SimFallback"));

    // 4. Phase 3B: convert-vision --emit-fixture-vis ... --out-dir ... + multimodal infer --image
    let vis_fixture = root.join("st_vis");
    let conv_vis = Command::new(bin_path())
        .args([
            "convert-vision",
            "--emit-fixture-vis",
            vis_fixture.to_str().unwrap(),
            "--out-dir",
            model_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        conv_vis.status.success(),
        "convert-vision failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&conv_vis.stdout),
        String::from_utf8_lossy(&conv_vis.stderr)
    );
    assert!(String::from_utf8_lossy(&conv_vis.stdout).contains("format=DHVIS001"));
    assert!(model_dir.join("model.saebyeok-vis").is_file());

    let ppm_path = root.join("probe.ppm");
    let ppm_bytes = saebyeok_core::RgbImage::deterministic_test_pattern(16, 16, 9).to_ppm_p6_bytes();
    fs::write(&ppm_path, ppm_bytes).expect("write probe.ppm");

    let mm_inf = Command::new(bin_path())
        .args([
            "infer",
            "--model-dir",
            model_dir.to_str().unwrap(),
            "--prompt",
            "이미지 요약",
            "--image",
            ppm_path.to_str().unwrap(),
            "--max-tokens",
            "4",
            "--sim",
        ])
        .output()
        .unwrap();
    assert!(
        mm_inf.status.success(),
        "multimodal infer failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&mm_inf.stdout),
        String::from_utf8_lossy(&mm_inf.stderr)
    );
    assert!(String::from_utf8_lossy(&mm_inf.stdout).contains("saebyeokctl infer complete"));
}

#[test]
fn cli_phase4_gate_status_motor_act_and_sleep_distill_e2() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("target")
        .join("test_tmp")
        .join(format!("saebyeokctl_p4_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    let _guard = TempDirGuard(root.clone());

    // 1. gate-status --sim --json-out
    let gs_json = root.join("gate_status.json");
    let gs = Command::new(bin_path())
        .args(["gate-status", "--sim", "--json-out", gs_json.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        gs.status.success(),
        "gate-status failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&gs.stdout),
        String::from_utf8_lossy(&gs.stderr)
    );
    let gs_out = String::from_utf8_lossy(&gs.stdout);
    assert!(gs_out.contains("\"default_surface\": \"VirtWayland\""));
    assert!(gs_out.contains("\"virtual_seat\": \"seat_saebyeok\""));
    assert!(gs_out.contains("\"virtual_input_id\": \"0xDAE4:0x0001\""));
    assert!(gs_out.contains("\"within_10ms_sla\": true"));
    assert!(gs_out.contains("\"rollback_within_240ms_sla\": true"));
    assert!(gs_json.is_file());

    // 2. motor-act VirtWayland release-all --sim
    let ma_virt = Command::new(bin_path())
        .args([
            "motor-act",
            "--surface",
            "virt-wayland",
            "--op",
            "release-all",
            "--sim",
        ])
        .output()
        .unwrap();
    assert!(
        ma_virt.status.success(),
        "motor-act virt-wayland failed: {}",
        String::from_utf8_lossy(&ma_virt.stderr)
    );
    let ma_virt_out = String::from_utf8_lossy(&ma_virt.stdout);
    assert!(ma_virt_out.contains("\"allow_actuation\": true"));
    assert!(ma_virt_out.contains("\"seat0_interference\": false"));

    // 3. motor-act SharedPrimary human evdev preemption (< 10 ms yield + all keys up)
    let ma_yield = Command::new(bin_path())
        .args([
            "motor-act",
            "--surface",
            "shared-primary",
            "--op",
            "button-click",
            "--x",
            "640",
            "--y",
            "480",
            "--button",
            "1",
            "--human-evdev-ms",
            "1.5",
            "--sim",
        ])
        .output()
        .unwrap();
    assert!(ma_yield.status.success());
    let ma_yield_out = String::from_utf8_lossy(&ma_yield.stdout);
    assert!(ma_yield_out.contains("\"allow_actuation\": false"));
    assert!(ma_yield_out.contains("\"yield_active\": true"));
    assert!(ma_yield_out.contains("\"emit_all_keys_up\": true"));
    assert!(ma_yield_out.contains("\"within_10ms_sla\": true"));
    assert!(ma_yield_out.contains("\"seat0_interference\": false"));

    // 4. motor-act fail-closed bounds rejections (x > 16384, button 9, keycode 116 POWER)
    for bad_args in [
        &["motor-act", "--surface", "virt-wayland", "--op", "pointer-move", "--x", "20000", "--y", "10"][..],
        &["motor-act", "--surface", "virt-wayland", "--op", "button-click", "--button", "9"][..],
        &["motor-act", "--surface", "virt-wayland", "--op", "key-tap", "--keycode", "116"][..],
        &["motor-act", "--surface", "virt-wayland", "--op", "key-tap", "--keycode", "99"][..],
    ] {
        let bad = Command::new(bin_path()).args(bad_args).output().unwrap();
        assert!(
            !bad.status.success(),
            "expected motor-act to fail closed for {bad_args:?}"
        );
    }

    // 5. sleep-distill --sim (standalone isolated 4L fixture with RAII cleanup)
    let sd_sim = Command::new(bin_path())
        .args(["sleep-distill", "--sim"])
        .output()
        .unwrap();
    assert!(
        sd_sim.status.success(),
        "sleep-distill --sim failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sd_sim.stdout),
        String::from_utf8_lossy(&sd_sim.stderr)
    );
    let sd_sim_out = String::from_utf8_lossy(&sd_sim.stdout);
    assert!(sd_sim_out.contains("\"generation_epoch\": 1"));
    assert!(sd_sim_out.contains("\"active_gen\": \"GenA\""));
    assert!(sd_sim_out.contains("\"target_layer_idx\": 3"));
    assert!(sd_sim_out.contains("\"immutable_base_verified\": true"));
    assert!(sd_sim_out.contains("\"kv_drift\": 0.0"));

    // 6. sleep-distill --model-dir <DIR> twice -> GenA (epoch 1) -> GenB (epoch 2) ping-pong
    let fix_dir = root.join("st_4l");
    let model_dir = root.join("model_4l");
    let _ = saebyeok_slab::emit_deterministic_4l_fixture(&fix_dir).unwrap();
    let _ = saebyeok_slab::convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).unwrap();

    let sd1 = Command::new(bin_path())
        .args(["sleep-distill", "--model-dir", model_dir.to_str().unwrap(), "--sim"])
        .output()
        .unwrap();
    assert!(sd1.status.success());
    assert!(String::from_utf8_lossy(&sd1.stdout).contains("\"active_gen\": \"GenA\""));
    assert!(model_dir.join("model.saebyeok-sleep").is_file());

    let sd2 = Command::new(bin_path())
        .args(["sleep-distill", "--model-dir", model_dir.to_str().unwrap(), "--sim"])
        .output()
        .unwrap();
    assert!(sd2.status.success());
    let sd2_out = String::from_utf8_lossy(&sd2.stdout);
    assert!(sd2_out.contains("\"generation_epoch\": 2"));
    assert!(sd2_out.contains("\"active_gen\": \"GenB\""));
    assert!(sd2_out.contains("\"immutable_base_verified\": true"));
    assert!(sd2_out.contains("\"kv_drift\": 0.0"));
}

fn extract_json_line<'a>(json_text: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    json_text
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with(&needle))
        .unwrap_or_else(|| panic!("missing JSON key '{key}' in:\n{json_text}"))
}

#[test]
fn cli_resident_ipc_infer_json_out_and_sleep_anchor_invariance() {
    use std::time::{Duration, Instant};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("target")
        .join("test_tmp")
        .join(format!("saebyeokctl_p4_ipc_e2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    let _guard = TempDirGuard(root.clone());

    let fix_dir = root.join("st_4l");
    let model_dir = root.join("model_4l");
    let ipc_ring_path = root.join("resident_ipc.ring");
    let before_json = root.join("out").join("before.json");
    let after_json = root.join("out").join("after.json");

    let _ = saebyeok_slab::emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = saebyeok_slab::convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5)
        .expect("convert 4L");

    let cfg = saebyeokd::ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ipc_ring_path.clone(),
        sensory_ring_path: None,
        gate_agent_sock: None,
        prefer_sim: true,
        max_seq_len: 256,
        l3_bytes: 16 * 1024 * 1024,
        idle_deepsleep_sec: 1800.0,
        scanout_active: true,
        num_slots: 8,
        max_requests: None,
        ..saebyeokd::ResidentDaemonConfig::default()
    };
    let daemon_handle = std::thread::spawn(move || saebyeokd::run_resident_daemon(&cfg));

    // Wait for resident daemon readiness via `saebyeokctl daemon-ping --ipc-ring`
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let ping = Command::new(bin_path())
            .args(["daemon-ping", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
            .output()
            .unwrap();
        if ping.status.success() {
            break;
        }
        if Instant::now() >= deadline {
            panic!(
                "daemon-ping failed to reach resident daemon: {}",
                String::from_utf8_lossy(&ping.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    let prompt = "Systems programming requires deterministic memory layout.";

    // 1. Clean untainted anchor prompt with `--json-out before.json`
    let inf_before = Command::new(bin_path())
        .args([
            "infer",
            "--ipc-ring",
            ipc_ring_path.to_str().unwrap(),
            "--prompt",
            prompt,
            "--max-tokens",
            "8",
            "--temp",
            "0.0",
            "--json-out",
            before_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        inf_before.status.success(),
        "before infer failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&inf_before.stdout),
        String::from_utf8_lossy(&inf_before.stderr)
    );
    assert!(before_json.is_file(), "before.json was not written");

    // 2. Two consecutive empty-queue `sleep-distill --ipc-ring` calls (GenA epoch 1 -> GenB epoch 2)
    for (epoch, gen_label) in [(1u64, "GenA"), (2u64, "GenB")] {
        let sd = Command::new(bin_path())
            .args([
                "sleep-distill",
                "--ipc-ring",
                ipc_ring_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            sd.status.success(),
            "sleep-distill epoch {epoch} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&sd.stdout),
            String::from_utf8_lossy(&sd.stderr)
        );
        let sd_out = String::from_utf8_lossy(&sd.stdout);
        assert!(sd_out.contains("\"status\":\"ok\""), "got: {sd_out}");
        assert!(sd_out.contains(&format!("\"generation_epoch\":{epoch}")), "got: {sd_out}");
        assert!(sd_out.contains(&format!("\"active_gen\":\"{gen_label}\"")), "got: {sd_out}");
        assert!(
            sd_out.contains("\"anchor_interference\":0.000000"),
            "non-zero anchor_interference: {sd_out}"
        );
    }

    // 3. Re-send exact same clean anchor prompt with `--json-out after.json`
    let inf_after = Command::new(bin_path())
        .args([
            "infer",
            "--ipc-ring",
            ipc_ring_path.to_str().unwrap(),
            "--prompt",
            prompt,
            "--max-tokens",
            "8",
            "--temp",
            "0.0",
            "--json-out",
            after_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        inf_after.status.success(),
        "after infer failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&inf_after.stdout),
        String::from_utf8_lossy(&inf_after.stderr)
    );
    assert!(after_json.is_file(), "after.json was not written");

    // 4. Verify `gate-status --ipc-ring` reports `sleep_epoch=2`, `sleep_hits=0`
    let gs = Command::new(bin_path())
        .args(["gate-status", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(gs.status.success(), "gate-status failed: {}", String::from_utf8_lossy(&gs.stderr));
    let gs_out = String::from_utf8_lossy(&gs.stdout);
    assert!(gs_out.contains("\"sleep_epoch\":2"), "got: {gs_out}");
    assert!(gs_out.contains("\"sleep_hits\":0"), "got: {gs_out}");

    // 5. Stop resident daemon cleanly
    let stop = Command::new(bin_path())
        .args(["daemon-stop", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(stop.status.success(), "daemon-stop failed: {}", String::from_utf8_lossy(&stop.stderr));
    let summary = daemon_handle
        .join()
        .expect("daemon thread join")
        .expect("daemon clean exit");
    assert_eq!(summary.sleep_epoch, 2);
    assert_eq!(summary.sleep_hits, 0);

    // 6. Verify before.json and after.json schema & bit-identical response_text + response_sha256
    let before_txt = fs::read_to_string(&before_json).expect("read before.json");
    let after_txt = fs::read_to_string(&after_json).expect("read after.json");
    for txt in [&before_txt, &after_txt] {
        assert!(txt.contains("\"mode\": \"resident-ipc\""), "got:\n{txt}");
        assert!(txt.contains("\"request_id\": 1,"), "got:\n{txt}");
        assert!(txt.contains("\"generated_tokens\":"), "got:\n{txt}");
        assert!(txt.contains("\"tokens_generated\":"), "got:\n{txt}");
        assert!(txt.contains("\"reflection_turns\":"), "got:\n{txt}");
        assert!(txt.contains("\"tainted\": false,"), "got:\n{txt}");
        assert!(txt.contains("\"tool_call_cmd\":"), "got:\n{txt}");
        assert!(txt.contains("\"ipc_rtt_ms\":"), "got:\n{txt}");
    }
    assert_eq!(
        extract_json_line(&before_txt, "response_text"),
        extract_json_line(&after_txt, "response_text")
    );
    assert_eq!(
        extract_json_line(&before_txt, "response_sha256"),
        extract_json_line(&after_txt, "response_sha256")
    );
    assert_eq!(
        extract_json_line(&before_txt, "generated_tokens"),
        extract_json_line(&after_txt, "generated_tokens")
    );
}

struct ChildProcessGuard(Option<std::process::Child>);

impl ChildProcessGuard {
    fn new(child: std::process::Child) -> Self {
        Self(Some(child))
    }

    fn wait_with_output(mut self) -> std::io::Result<std::process::Output> {
        self.0.take().expect("child").wait_with_output()
    }
}

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

enum CliGateGuard {
    Child(Option<ChildProcessGuard>),
    Thread {
        shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<Result<saebyeok_gate::GateServerSummary, String>>>,
    },
}

impl CliGateGuard {
    fn finish(mut self) {
        match &mut self {
            CliGateGuard::Child(c_opt) => {
                if let Some(c) = c_opt.take() {
                    let out = c.wait_with_output().expect("wait saebyeok-gated");
                    assert!(
                        out.status.success(),
                        "saebyeok-gated failed: stdout={} stderr={}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
            }
            CliGateGuard::Thread { shutdown, handle } => {
                shutdown.store(true, std::sync::atomic::Ordering::SeqCst);
                if let Some(h) = handle.take() {
                    let s = h.join().expect("gate thread join").expect("gate clean exit");
                    assert!(s.stopped_cleanly);
                }
            }
        }
    }
}

impl Drop for CliGateGuard {
    fn drop(&mut self) {
        if let CliGateGuard::Thread { shutdown, handle } = self {
            shutdown.store(true, std::sync::atomic::Ordering::SeqCst);
            if let Some(h) = handle.take() {
                let _ = h.join();
            }
        }
    }
}

fn extract_kv_token<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    text.split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
}

#[test]
fn cli_phase5_live_gate_status_motor_act_and_gate_approve_e2() {
    use std::process::Stdio;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use saebyeok_gate::{
        run_gate_server_with_shutdown, sha256, to_hex, GateServerConfig, GateSocketClient,
    };

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("target")
        .join("test_tmp")
        .join(format!("saebyeokctl_p5_live_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    let _guard = TempDirGuard(root.clone());

    #[cfg(unix)]
    let sock_base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(format!("sbctl_p5_{}", std::process::id()));
    #[cfg(not(unix))]
    let sock_base = root.join("socks");
    let _ = fs::remove_dir_all(&sock_base);
    fs::create_dir_all(&sock_base).expect("create sock_base");
    let _sock_guard = TempDirGuard(sock_base.clone());

    let run_dir = sock_base.join("run");
    let agent_sock = run_dir.join("agent.sock");
    let approve_sock = run_dir.join("approve.sock");
    let sandbox_dir = root.join("sandbox");
    let state_dir = root.join("state");
    let fix_dir = root.join("st_4l");
    let model_dir = root.join("model_4l");
    let ipc_ring_path = root.join("saebyeokd_p5_cli.ring");
    let key_file = root.join("operator_hmac.key");

    fs::create_dir_all(&sandbox_dir).unwrap();
    fs::create_dir_all(&state_dir).unwrap();
    let key = sha256(b"saebyeokctl-phase5-cli-operator-key");
    let key_hex = to_hex(&key);
    fs::write(&key_file, format!("{key_hex}\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&key_file, fs::Permissions::from_mode(0o600)).unwrap();
    }

    let _ = saebyeok_slab::emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    let _ = saebyeok_slab::convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5)
        .expect("convert 4L");

    let ctl_bin = PathBuf::from(bin_path());
    let bin_dir = ctl_bin.parent().expect("bin dir");
    let gated_bin = bin_dir.join(format!("saebyeok-gated{}", std::env::consts::EXE_SUFFIX));
    let saebyeokd_bin = bin_dir.join(format!("saebyeokd{}", std::env::consts::EXE_SUFFIX));

    // 1. Start live saebyeok-gated --serve
    let gate_guard = if gated_bin.is_file() {
        let child = Command::new(&gated_bin)
            .args([
                "--serve",
                "--sandbox-root",
                sandbox_dir.to_str().unwrap(),
                "--state-root",
                state_dir.to_str().unwrap(),
                "--agent-sock",
                agent_sock.to_str().unwrap(),
                "--approve-sock",
                approve_sock.to_str().unwrap(),
                "--hmac-key-file",
                key_file.to_str().unwrap(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn saebyeok-gated");
        CliGateGuard::Child(Some(ChildProcessGuard::new(child)))
    } else {
        let shutdown = Arc::new(AtomicBool::new(false));
        let sc = Arc::clone(&shutdown);
        let cfg = GateServerConfig::new(
            sandbox_dir.clone(),
            state_dir.clone(),
            agent_sock.clone(),
            approve_sock.clone(),
            key,
        );
        let h = std::thread::spawn(move || run_gate_server_with_shutdown(&cfg, Some(sc)));
        CliGateGuard::Thread {
            shutdown,
            handle: Some(h),
        }
    };

    let g_deadline = Instant::now() + Duration::from_secs(10);
    let mut approve_client = loop {
        if let (Ok(mut a), Ok(ap)) = (
            GateSocketClient::connect_agent(&agent_sock, Duration::from_secs(2)),
            GateSocketClient::connect_approve(&approve_sock, Duration::from_secs(2)),
        ) {
            if a.ping_status().is_ok() {
                break ap;
            }
        }
        if Instant::now() >= g_deadline {
            panic!("saebyeok-gated failed to start");
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    // 2. Start live resident saebyeokd --gate-sock <agent_sock>
    let mut saebyeokd_thread_opt = None;
    let saebyeokd_child_opt = if saebyeokd_bin.is_file() {
        Some(ChildProcessGuard::new(
            Command::new(&saebyeokd_bin)
                .args([
                    "--model-dir",
                    model_dir.to_str().unwrap(),
                    "--ipc-ring",
                    ipc_ring_path.to_str().unwrap(),
                    "--gate-sock",
                    agent_sock.to_str().unwrap(),
                    "--sim",
                    "--max-seq-len",
                    "256",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn saebyeokd"),
        ))
    } else {
        let dcfg = saebyeokd::ResidentDaemonConfig {
            model_dir: model_dir.clone(),
            ipc_ring_path: ipc_ring_path.clone(),
            sensory_ring_path: None,
            gate_agent_sock: Some(agent_sock.clone()),
            prefer_sim: true,
            max_seq_len: 256,
            l3_bytes: 16 * 1024 * 1024,
            idle_deepsleep_sec: 1800.0,
            scanout_active: true,
            num_slots: 8,
            max_requests: None,
            ..saebyeokd::ResidentDaemonConfig::default()
        };
        saebyeokd_thread_opt = Some(std::thread::spawn(move || saebyeokd::run_resident_daemon(&dcfg)));
        None
    };

    // Wait for saebyeokd readiness via daemon-ping
    let d_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let ping = Command::new(bin_path())
            .args(["daemon-ping", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
            .output()
            .unwrap();
        if ping.status.success() {
            let p_out = String::from_utf8_lossy(&ping.stdout);
            assert!(p_out.contains("\"gate_connected\":true"), "got: {p_out}");
            break;
        }
        if Instant::now() >= d_deadline {
            panic!("saebyeokd failed to answer daemon-ping");
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    // 3. `saebyeokctl gate-status --gate-sock <agent_sock> --json-out ...`
    let gs_json = root.join("live_gate_status.json");
    let gs = Command::new(bin_path())
        .args([
            "gate-status",
            "--gate-sock",
            agent_sock.to_str().unwrap(),
            "--json-out",
            gs_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        gs.status.success(),
        "gate-status --gate-sock failed: {}",
        String::from_utf8_lossy(&gs.stderr)
    );
    let gs_out = String::from_utf8_lossy(&gs.stdout);
    assert!(gs_out.contains("\"helper_active\":"), "{gs_out}");
    assert!(gs_out.contains("\"wayland_display\":"), "{gs_out}");
    assert!(gs_out.contains("\"evdev_watched_fds\":"), "{gs_out}");
    assert!(gs_out.contains("\"seat0_uinput_opens\":0"), "{gs_out}");
    assert!(gs_out.contains("\"rollbacks\":0"), "{gs_out}");
    assert!(gs_json.is_file());

    // 4. `saebyeokctl motor-act --gate-sock <agent_sock> --surface virt-wayland --op pointer-move --x 320 --y 240`
    let ma_json = root.join("live_motor_act.json");
    let ma = Command::new(bin_path())
        .args([
            "motor-act",
            "--gate-sock",
            agent_sock.to_str().unwrap(),
            "--surface",
            "virt-wayland",
            "--op",
            "pointer-move",
            "--x",
            "320",
            "--y",
            "240",
            "--json-out",
            ma_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    #[cfg(feature = "desktop-motor")]
    {
        assert!(
            ma.status.success(),
            "motor-act --gate-sock failed: {}",
            String::from_utf8_lossy(&ma.stderr)
        );
        let ma_out = String::from_utf8_lossy(&ma.stdout);
        assert!(ma_out.contains("\"mode\": \"live-gate-sock\""), "{ma_out}");
        assert!(ma_out.contains("\"ops_executed\": 0"), "{ma_out}");
        assert!(ma_out.contains("\"ops_simulated\": 1"), "{ma_out}");
        assert!(ma_out.contains("\"simulated\": true"), "{ma_out}");
        assert!(ma_out.contains("\"preempted\": false"), "{ma_out}");
        assert!(ma_out.contains("\"seat0_uinput_accessed\": false"), "{ma_out}");
        assert!(ma_out.contains("\"seat0_interference\": false"), "{ma_out}");
        assert!(ma_json.is_file());

        // 4b. `saebyeokctl motor-act --gate-sock ... --surface shared-primary --inject-evdev` preempts <10ms
        let ma_preempt = Command::new(bin_path())
            .args([
                "motor-act",
                "--gate-sock",
                agent_sock.to_str().unwrap(),
                "--surface",
                "shared-primary",
                "--op",
                "button-click",
                "--x",
                "100",
                "--y",
                "100",
                "--button",
                "1",
                "--inject-evdev",
            ])
            .output()
            .unwrap();
        assert!(
            ma_preempt.status.success(),
            "motor-act --inject-evdev failed: {}",
            String::from_utf8_lossy(&ma_preempt.stderr)
        );
        let mp_out = String::from_utf8_lossy(&ma_preempt.stdout);
        assert!(mp_out.contains("\"preempted\": true"), "{mp_out}");
        assert!(mp_out.contains("\"evdev_preempted\": true"), "{mp_out}");
        assert!(mp_out.contains("\"within_10ms_sla\": true"), "{mp_out}");
        assert!(mp_out.contains("\"stuck_keys\": 0"), "{mp_out}");
    }
    #[cfg(not(feature = "desktop-motor"))]
    {
        assert!(
            !ma.status.success(),
            "headless build must reject live motor-act --gate-sock fail-closed"
        );
        let ma_err = String::from_utf8_lossy(&ma.stderr);
        assert!(
            ma_err.contains("FEATURE_DISABLED: desktop-motor"),
            "expected FEATURE_DISABLED: desktop-motor, got: {ma_err}"
        );
    }

    // 5. Trigger tainted Tier 2 challenge via `saebyeokctl infer --ipc-ring ... --tainted`
    let inf_tainted = Command::new(bin_path())
        .args([
            "infer",
            "--ipc-ring",
            ipc_ring_path.to_str().unwrap(),
            "--tainted",
            "--max-tokens",
            "4",
            "--prompt",
            "Run <action_mutate path=\"approved_cli.cfg\" fault=\"0\" session=\"cli-tainted-01\">cli_operator_ok</action_mutate>",
        ])
        .output()
        .unwrap();
    assert!(
        inf_tainted.status.success(),
        "tainted infer failed: {}",
        String::from_utf8_lossy(&inf_tainted.stderr)
    );
    let inf_out = String::from_utf8_lossy(&inf_tainted.stdout);
    assert!(inf_out.contains("APPROVAL_REQUIRED"), "{inf_out}");
    let nonce_hex = extract_kv_token(&inf_out, "nonce").expect("nonce token").to_owned();
    let sess_id = extract_kv_token(&inf_out, "session").expect("session token").to_owned();
    assert_eq!(sess_id, "cli-tainted-01");
    assert!(!sandbox_dir.join("approved_cli.cfg").exists());

    // 6. `saebyeokctl gate-approve --approve-sock <agent_sock> --list` MUST fail closed!
    let bad_ch = Command::new(bin_path())
        .args(["gate-approve", "--approve-sock", agent_sock.to_str().unwrap(), "--list"])
        .output()
        .unwrap();
    assert!(
        !bad_ch.status.success(),
        "gate-approve MUST reject agent.sock path fail-closed"
    );

    // 7. `saebyeokctl gate-approve --approve-sock <approve_sock> --list` shows challenge
    let list_out = Command::new(bin_path())
        .args([
            "gate-approve",
            "--approve-sock",
            approve_sock.to_str().unwrap(),
            "--list",
        ])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "gate-approve --list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_txt = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_txt.contains("\"pending_count\": 1"), "{list_txt}");
    assert!(list_txt.contains(&nonce_hex), "{list_txt}");

    // 8. `saebyeokctl gate-approve` signs & submits single-use token -> succeeds ONCE!
    let app_json = root.join("approve_receipt.json");
    let approve_cmd = Command::new(bin_path())
        .args([
            "gate-approve",
            "--approve-sock",
            approve_sock.to_str().unwrap(),
            "--hmac-key-file",
            key_file.to_str().unwrap(),
            "--nonce",
            &nonce_hex,
            "--session",
            &sess_id,
            "--action-cmd",
            "mutate:approved_cli.cfg:cli_operator_ok",
            "--json-out",
            app_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        approve_cmd.status.success(),
        "gate-approve failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&approve_cmd.stdout),
        String::from_utf8_lossy(&approve_cmd.stderr)
    );
    let app_txt = String::from_utf8_lossy(&approve_cmd.stdout);
    assert!(app_txt.contains("\"mode\": \"approved\""), "{app_txt}");
    assert!(app_txt.contains("TxCommitted("), "{app_txt}");
    assert!(app_json.is_file());
    assert_eq!(
        fs::read(sandbox_dir.join("approved_cli.cfg")).unwrap(),
        b"cli_operator_ok"
    );

    // 9. Replay of exact same nonce MUST fail closed!
    let replay_cmd = Command::new(bin_path())
        .args([
            "gate-approve",
            "--approve-sock",
            approve_sock.to_str().unwrap(),
            "--hmac-key-file",
            key_file.to_str().unwrap(),
            "--nonce",
            &nonce_hex,
            "--session",
            &sess_id,
            "--action-cmd",
            "mutate:approved_cli.cfg:cli_operator_ok",
        ])
        .output()
        .unwrap();
    assert!(
        !replay_cmd.status.success(),
        "replayed gate-approve nonce MUST fail closed"
    );

    // 10. Clean shutdown of both daemons
    let stop = Command::new(bin_path())
        .args(["daemon-stop", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(stop.status.success());

    if let Some(child_guard) = saebyeokd_child_opt {
        let out = child_guard.wait_with_output().expect("wait saebyeokd");
        assert!(out.status.success());
    }
    if let Some(handle) = saebyeokd_thread_opt {
        let _ = handle.join().expect("join saebyeokd").expect("saebyeokd ok");
    }

    approve_client.request_stop().expect("stop saebyeok-gated");
    gate_guard.finish();
    assert!(!agent_sock.exists());
    assert!(!approve_sock.exists());
}
