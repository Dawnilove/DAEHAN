#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Stage 2 (`U-A1`) air-gapped native integration tests for `InferenceBackendPort`:
//! 1. Synthetic `GQA Dense` (`Llama` SwiGLU & `Gemma2` GeGLU) `import` -> `NativeSaebyeokBackend`.
//! 2. Synthetic `Qwen4` (`HC4` + `DHPLE001` `PleDirectStore` + `QSA` + `1L MTP` + `HybridSamMtpGate`)
//!    `import` -> `NativeSaebyeokBackend` with `100%` lossless greedy parity.
//! 3. Resident `saebyeokd` (`DHSLAB02` file-backed mmap, `DHFR` `16 KiB+`, `DHST` streaming,
//!    hot-swap, prefix cache taint isolation, and spinal gate rollback).
//! (Layer-4 `ExternalOpenAiBackend` HTTP/1.1 tests live in `crates/saebyeokctl/tests/external_openai_backend_e2.rs`.)

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use saebyeok_contract::{
    AttentionKind, FfnKind, IpcControlOp, IpcControlPacket, IpcPromptPacket, ResidualKind,
};
use saebyeok_core::{
    BackendChatMessage, BackendChatRole, BackendInferRequest, BackendKind, InferenceBackendPort,
    ToolChoicePolicy,
};
use saebyeok_slab::{
    emit_synthetic_dense_hf_fixture, emit_synthetic_qwen4_hf_fixture, import_huggingface_model,
    UniversalImportOptions,
};
use saebyeokd::{
    run_resident_daemon, send_control_over_shared_ipc, send_prompt_over_shared_ipc,
    NativeSaebyeokBackend, ResidentDaemonConfig,
};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("ua1_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn synthetic_dense_llama_and_gemma_import_to_native_backend_roundtrip() {
    let root = temp_test_dir("dense_roundtrip");
    let _guard = TempDirGuard(root.clone());

    for (tag, is_gemma, expected_ffn) in [
        ("llama", false, FfnKind::DenseSwiGlu),
        ("gemma", true, FfnKind::DenseGeGlu),
    ] {
        let hf_dir = root.join(format!("hf_{tag}"));
        let out_dir = root.join(format!("saebyeok_{tag}"));
        emit_synthetic_dense_hf_fixture(&hf_dir, is_gemma).expect("emit dense fixture");

        let rep = import_huggingface_model(&hf_dir, &out_dir, UniversalImportOptions::default())
            .expect("import dense fixture");
        assert_eq!(rep.hot_abi_version, 3);
        assert_eq!(rep.arch_spec.ffn_kind, expected_ffn);
        assert_eq!(rep.arch_spec.gemma_rms_norm_offset, is_gemma);
        assert!(rep.slab_file_bytes.is_none());
        assert!(rep.ple_file_bytes.is_none());
        assert!(out_dir.join("model.saebyeok-hot").is_file());
        assert!(out_dir.join("model_arch.json").is_file());

        let backend = NativeSaebyeokBackend::load(&out_dir, true, 256).expect("load dense v3 backend");
        let port: &dyn InferenceBackendPort = &backend;
        assert_eq!(port.backend_kind(), BackendKind::NativeSaebyeok);
        port.health_check().expect("dense health_check");
        let models = port.list_models().expect("dense list_models");
        assert_eq!(models.len(), 1);
        let arch = models[0].arch_spec.as_ref().expect("arch_spec present");
        assert_eq!(arch.ffn_kind, expected_ffn);
        assert_eq!(arch.layer_attention, vec![AttentionKind::Gqa; 2]);

        let req = BackendInferRequest {
            model_id: models[0].id.clone(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "hello world")],
            max_tokens: 6,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: ToolChoicePolicy::default(),
            seed: None,
            enable_thinking: false,
        };
        let resp = port.infer(&req).expect("dense infer ok");
        assert!(resp.prompt_tokens > 0);
        assert!(resp.completion_tokens > 0);

        let telem = backend
            .composable_v3_telemetry()
            .expect("v3 telemetry present");
        assert!(
            telem.dense_gpu_ffn_launches > 0,
            "{tag}: expected GPU Dense FFN kernel launches > 0"
        );
    }
}

#[test]
fn synthetic_qwen4_hc4_ple_qsa_mtp_import_to_native_backend_and_lossless_parity() {
    let root = temp_test_dir("qwen4_roundtrip");
    let _guard = TempDirGuard(root.clone());

    let hf_dir = root.join("hf_qwen4");
    let out_dir = root.join("saebyeok_qwen4");
    emit_synthetic_qwen4_hf_fixture(&hf_dir).expect("emit qwen4 fixture");

    let rep = import_huggingface_model(&hf_dir, &out_dir, UniversalImportOptions::default())
        .expect("import qwen4 fixture");
    assert_eq!(rep.hot_abi_version, 3);
    assert_eq!(rep.arch_spec.residual_kind, ResidualKind::HyperConnection4);
    assert_eq!(rep.arch_spec.ffn_kind, FfnKind::SparseMoe);
    assert!(rep.arch_spec.has_ple);
    assert_eq!(rep.arch_spec.mtp_num_layers, 1);
    assert!(rep.slab_file_bytes.unwrap_or(0) > 0);
    assert!(rep.ple_file_bytes.unwrap_or(0) > 0);
    assert_eq!(rep.ple_shards, 4);
    assert_eq!(rep.ple_total_rows, 320);
    assert!(out_dir.join("model.saebyeok-ple").is_file());
    assert!(out_dir.join("model.saebyeok-slab").is_file());

    let backend = NativeSaebyeokBackend::load(&out_dir, true, 256).expect("load qwen4 v3 backend");
    let port: &dyn InferenceBackendPort = &backend;
    port.health_check().expect("qwen4 health_check");
    let models = port.list_models().expect("qwen4 list_models");
    assert_eq!(models.len(), 1);
    assert!(models[0].capabilities.supports_ple);
    assert!(models[0].capabilities.supports_speculative);

    let req = BackendInferRequest {
        model_id: models[0].id.clone(),
        messages: vec![BackendChatMessage::new(
            BackendChatRole::User,
            "abcabcabcabc hello",
        )],
        max_tokens: 8,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::default(),
        seed: None,
        enable_thinking: false,
    };

    // 1. Strict M=1 baseline
    backend.set_speculative_enabled(false).expect("disable spec");
    let resp_m1 = port.infer(&req).expect("qwen4 M=1 infer");

    // 2. Lossless HybridSamMtpGate (SAM + 1L MTP + 16K shortlist)
    backend.set_speculative_enabled(true).expect("enable spec");
    let resp_spec = port.infer(&req).expect("qwen4 spec infer");

    assert_eq!(
        resp_m1.content, resp_spec.content,
        "Clause 12 lossless greedy parity mismatch between M=1 and HybridSamMtpGate!"
    );
    assert_eq!(resp_m1.completion_tokens, resp_spec.completion_tokens);

    let telem = backend
        .composable_v3_telemetry()
        .expect("qwen4 telemetry present");
    assert!(telem.hc4_gpu_launches > 0, "expected GPU HC4 kernel launches");
    assert!(
        telem.qsa_indexer_launches > 0,
        "expected GPU QSA indexer launches"
    );
    assert!(telem.ple_lookups > 0, "expected Layer-0-overlapped PLE lookups");
    assert!(
        telem.ple_cache_hits > 0,
        "expected warm W-TinyLFU PLE cache hits on second turn"
    );
    assert!(
        telem.mtp_draft_launches > 0,
        "expected GPU 1L MTP + 16K shortlist draft launches"
    );
}

#[test]
fn wave2_file_backed_slab_prefix_kv_bit_exact_parity_and_reclaim_wake() {
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::{HeterogeneousInferenceEngine, PromptTurnOptions};

    let root = temp_test_dir("w2_prefix_reclaim");
    let _guard = TempDirGuard(root.clone());
    let fixture_dir = root.join("fixture_4l");
    let model_dir = root.join("model_4l");
    emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine = HeterogeneousInferenceEngine::load_with_headroom(&model_dir, true, 128, 15.0)
        .expect("load 4L with custom headroom");
    assert!(engine.is_slab_file_backed(), "DHSLAB02 must be file-backed ReadOnlyFileMmap");
    assert!((engine.vram_headroom_pct() - 15.0).abs() < 1e-9);
    assert!(engine.vq_cache_active_chunks() > 0);

    // 1. Multi-turn Prefix KV / DeltaNet reuse with bit-exact 0.0 logit & token parity.
    let sys = Some("You are SAEBYEOK OS runtime assistant.");
    let turn1 = engine
        .run_prompt_turn(sys, "Shared conversation context alpha beta gamma.", 6, 0.0, false)
        .expect("turn 1");
    assert_eq!(turn1.prefix_cache_hit_tokens, 0);
    assert!(engine.prefix_cache_len() >= 1);

    // Turn 2 extends Turn 1 user prompt -> must reuse cached prefix snapshot!
    let turn2_prompt = "Shared conversation context alpha beta gamma.\nFollow-up question?";
    let turn2_cached = engine
        .run_prompt_turn(sys, turn2_prompt, 6, 0.0, false)
        .expect("turn 2 cached");
    assert!(
        turn2_cached.prefix_cache_hit_tokens > 0,
        "expected prefix cache hit on Turn 2, got 0"
    );

    // Clear prefix cache and run Turn 2 fresh -> assert 0.0 ULP bit-exact parity!
    engine.clear_prefix_cache();
    let turn2_fresh = engine
        .run_prompt_turn(sys, turn2_prompt, 6, 0.0, false)
        .expect("turn 2 fresh");
    assert_eq!(turn2_fresh.prefix_cache_hit_tokens, 0);
    assert_eq!(
        turn2_cached.generated_ids, turn2_fresh.generated_ids,
        "Prefix KV/DeltaNet reuse MUST have 100% greedy token parity vs fresh prefill!"
    );
    let max_logit_diff = turn2_cached
        .first_token_logits
        .iter()
        .zip(turn2_fresh.first_token_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        max_logit_diff, 0.0,
        "Prefix KV/DeltaNet reuse MUST have 0.0 float drift vs fresh prefill (got {max_logit_diff})"
    );

    // 2. Streaming cancellation & seeded top_p sampling.
    let mut streamed_tokens = 0usize;
    let opts = PromptTurnOptions {
        top_p: 0.9,
        stop_sequences: &[],
        seed: Some(42),
        enable_thinking: false,
    };
    let mut cb = |_tok: u32, _delta: &str, _pt: usize, _gt: usize| -> bool {
        streamed_tokens += 1;
        streamed_tokens < 2
    };
    let canc_rep = engine
        .run_prompt_turn_with_options(None, "Stream cancel test", None, 10, 0.7, false, &opts, Some(&mut cb))
        .expect("streaming cancel turn");
    assert!(canc_rep.cancelled, "returning false from callback must cancel generation");
    assert!(canc_rep.generated_tokens <= 2);

    // 3. Explicit reclaim -> 0 VQ chunks + slab MADV_DONTNEED, then clean wake recovery!
    let rec = engine.reclaim_memory_now().expect("reclaim_memory_now");
    assert!(rec.triggered);
    assert_eq!(rec.vq_chunks_after, 0);
    assert!(rec.slab_reclaimed);
    assert_eq!(engine.vq_cache_active_chunks(), 0);

    let wake_turn = engine
        .run_prompt_turn(sys, turn2_prompt, 6, 0.0, false)
        .expect("wake turn after reclaim");
    assert!(
        wake_turn.vq_cache_active_chunks > 0,
        "VQ cache must recover cleanly on wake after idle/explicit reclaim"
    );
    assert_eq!(wake_turn.generated_ids, turn2_fresh.generated_ids);
}

#[test]
fn wave2_large_ipc_16kib_streaming_reclaim_hotswap_and_unload() {
    use saebyeok_contract::IpcLargePromptPayload;
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::{send_large_prompt_over_shared_ipc, send_large_prompt_stream_over_shared_ipc};

    let root = temp_test_dir("w2_ipc_hotswap");
    let _guard = TempDirGuard(root.clone());

    let f4_dir = root.join("fix4l");
    let model_a = root.join("model_a_4l");
    emit_deterministic_4l_fixture(&f4_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&f4_dir, &model_a, 0.5).expect("convert 4L");

    let hf_b = root.join("hf_llama");
    let model_b = root.join("model_b_llama");
    emit_synthetic_dense_hf_fixture(&hf_b, false).expect("emit dense");
    import_huggingface_model(&hf_b, &model_b, UniversalImportOptions::default()).expect("import dense");

    // Verify default ResidentDaemonConfig::max_seq_len >= 4096 per Clause 14!
    let def_cfg = ResidentDaemonConfig::default();
    assert!(def_cfg.max_seq_len >= 4096);

    let ring_path = root.join("w2_ipc.ring");
    let cfg = ResidentDaemonConfig {
        model_dir: model_a.clone(),
        ipc_ring_path: ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 4096,
        idle_reclaim_secs: 60,
        ..ResidentDaemonConfig::default()
    };

    let ring_client = ring_path.clone();
    let daemon_thread = thread::spawn(move || run_resident_daemon(&cfg));
    for _ in 0..300 {
        if ring_client.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }

    // 1. > 12 KiB (14 KiB+) multi-frame DHFR prompt round-trip over SharedIpcRing!
    // Uses 4+ 4096-B DHFR frames while staying compact in token count for the byte-level 4L fixture.
    let mut stop_seqs = Vec::new();
    for i in 0..16 {
        stop_seqs.push(format!("__NEVER_MATCH_STOP_{i}_{}__", "Z".repeat(768)));
    }
    let big_prompt = format!("hello {}", "a ".repeat(1000));
    let large_req = IpcLargePromptPayload {
        request_id: 101,
        max_new_tokens: 4,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: false,
        enable_thinking: false,
        seed: None,
        model_id: "default".to_owned(),
        system_utf8: String::new(),
        prompt_utf8: big_prompt,
        stop_sequences: stop_seqs,
        tools_json: String::new(),
        tool_choice_utf8: String::new(),
        sensory_slots: Vec::new(),
    };
    let encoded_wire_len = large_req.encode_bytes().expect("encode large req").len();
    assert!(
        encoded_wire_len > 12 * 1024,
        "expected > 12 KiB multi-frame DHFR payload, got {encoded_wire_len} B"
    );
    let (large_resp, _) =
        send_large_prompt_over_shared_ipc(&ring_client, &large_req, Duration::from_secs(30))
            .expect("16 KiB framed DHFR IPC must succeed");
    assert_eq!(large_resp.request_id, 101);
    assert!(
        !large_resp.text_utf8.starts_with("ERROR:"),
        "unexpected large IPC error: {}",
        large_resp.text_utf8
    );
    assert!(large_resp.completion_tokens > 0);

    // 2. True per-token DHST streaming over SharedIpcRing + early cancel!
    let stream_req = IpcLargePromptPayload {
        request_id: 102,
        max_new_tokens: 8,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: true,
        enable_thinking: false,
        seed: None,
        model_id: "default".to_owned(),
        system_utf8: String::new(),
        prompt_utf8: "stream test prompt".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        tool_choice_utf8: String::new(),
        sensory_slots: Vec::new(),
    };
    let mut got_deltas = 0usize;
    send_large_prompt_stream_over_shared_ipc(&ring_client, &stream_req, Duration::from_secs(30), |d| {
        if !d.is_final {
            got_deltas += 1;
        }
        got_deltas < 2 // cancel after 2 streaming chunks!
    })
    .expect("DHST streaming + cancel ok");
    assert!(got_deltas >= 1, "expected >= 1 streaming DHST delta");

    // 3. ReclaimMemoryNow over IPC!
    let (rec_resp, _) = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::ReclaimMemoryNow,
            request_id: 103,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(10),
    )
    .expect("ReclaimMemoryNow ok");
    assert!(rec_resp.text_utf8.contains("\"reclaimed\":true"));
    assert!(rec_resp.text_utf8.contains("\"vq_chunks_after\":0"));

    // 4. UnloadModel -> Ping shows loaded=false -> subsequent prompt lazily reloads!
    let (unl_resp, _) = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::UnloadModel,
            request_id: 104,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(10),
    )
    .expect("UnloadModel ok");
    assert!(unl_resp.text_utf8.contains("\"unloaded\":true"));

    let (lazy_resp, _) = send_prompt_over_shared_ipc(
        &ring_client,
        &IpcPromptPacket {
            request_id: 105,
            max_new_tokens: 4,
            temperature_milli: 0,
            tainted: false,
            prompt_utf8: "lazy reload check".to_owned(),
        },
        Duration::from_secs(30),
    )
    .expect("lazy reload prompt ok");
    assert!(!lazy_resp.text_utf8.starts_with("ERROR:"));

    // 5. Live HotSwapModel (model_a -> model_b) with 0 daemon restart!
    let (swap_resp, _) = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::HotSwapModel,
            request_id: 106,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: model_b.to_string_lossy().into_owned(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(30),
    )
    .expect("HotSwapModel ok");
    assert!(
        swap_resp.text_utf8.contains("\"swapped\":true")
            && swap_resp.text_utf8.contains("model_b_llama"),
        "unexpected swap response: {}",
        swap_resp.text_utf8
    );

    let (post_swap_resp, _) = send_prompt_over_shared_ipc(
        &ring_client,
        &IpcPromptPacket {
            request_id: 107,
            max_new_tokens: 4,
            temperature_milli: 0,
            tainted: false,
            prompt_utf8: "hello swapped".to_owned(),
        },
        Duration::from_secs(30),
    )
    .expect("post-swap prompt ok");
    assert!(!post_swap_resp.text_utf8.starts_with("ERROR:"));

    // 6. Clean DaemonStop!
    let _ = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 108,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(10),
    )
    .expect("DaemonStop ok");

    let summary = daemon_thread
        .join()
        .expect("daemon join")
        .expect("daemon exit ok");
    assert!(summary.requests_served >= 7);
}

#[test]
fn w3_major2_composable_v3_prefix_cache_taint_isolation() {
    use saebyeokd::ComposableV3Engine;

    let root = temp_test_dir("w3_major2_taint_prefix");
    let _guard = TempDirGuard(root.clone());
    let hf_dir = root.join("hf_dense");
    let model_dir = root.join("saebyeok_dense");

    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit synthetic dense");
    import_huggingface_model(&hf_dir, &model_dir, UniversalImportOptions::default())
        .expect("import dense");

    let mut engine = ComposableV3Engine::load(&model_dir, true, 128).expect("load ComposableV3");
    let shared_prompt = "The quick brown fox jumps over the lazy dog";

    // Turn 1 (untainted): cold prefill -> populates cache with cached_prefix_tainted = false.
    let r1 = engine
        .generate_turn_with_options(shared_prompt, 4, 0.0, 1.0, &[], None, false, None)
        .expect("turn 1 untainted");
    assert_eq!(r1.telemetry.prefix_cache_hits, 0);
    assert_eq!(r1.telemetry.prefix_cache_taint_blocks, 0);

    // Turn 2 (untainted, same prefix): MUST hit untainted prefix cache!
    let r2 = engine
        .generate_turn_with_options(shared_prompt, 4, 0.0, 1.0, &[], None, false, None)
        .expect("turn 2 untainted");
    assert_eq!(r2.telemetry.prefix_cache_hits, 1);
    assert!(r2.telemetry.prefix_cache_reused_tokens > 0);
    assert_eq!(r2.telemetry.prefix_cache_taint_blocks, 0);
    assert_eq!(r2.generated_ids, r1.generated_ids);

    // Turn 3 (tainted, same prefix): MUST NOT reuse untainted prefix cache!
    let r3 = engine
        .generate_turn_with_options(shared_prompt, 4, 0.0, 1.0, &[], None, true, None)
        .expect("turn 3 tainted");
    assert_eq!(
        r3.telemetry.prefix_cache_hits, 1,
        "untainted -> tainted MUST NOT reuse prefix cache"
    );
    assert_eq!(r3.telemetry.prefix_cache_taint_blocks, 1);

    // Turn 4 (tainted, same prefix): reuses tainted prefix cache cleanly.
    let r4 = engine
        .generate_turn_with_options(shared_prompt, 4, 0.0, 1.0, &[], None, true, None)
        .expect("turn 4 tainted");
    assert_eq!(r4.telemetry.prefix_cache_hits, 2);
    assert_eq!(r4.telemetry.prefix_cache_taint_blocks, 1);

    // Turn 5 (untainted, same prefix): MUST NOT reuse tainted prefix cache!
    let r5 = engine
        .generate_turn_with_options(shared_prompt, 4, 0.0, 1.0, &[], None, false, None)
        .expect("turn 5 untainted");
    assert_eq!(
        r5.telemetry.prefix_cache_hits, 2,
        "tainted -> untainted MUST NOT reuse prefix cache"
    );
    assert_eq!(r5.telemetry.prefix_cache_taint_blocks, 2);
    assert_eq!(r5.generated_ids, r1.generated_ids);
}

#[test]
fn w3_major4_streaming_dhfr_invokes_gate_records_anchor_and_skips_on_cancel_or_taint() {
    use saebyeok_contract::IpcLargePromptPayload;
    use saebyeok_gate::{run_gate_server_with_shutdown, GateServerConfig, GateSocketClient};
    use saebyeok_slab::{convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture};
    use saebyeokd::send_large_prompt_stream_over_shared_ipc;

    let root = temp_test_dir("w3_major4_stream_gate_anchor");
    let _guard = TempDirGuard(root.clone());
    let fix_dir = root.join("fix_4l");
    let model_dir = root.join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    // Helper running one isolated saebyeokd + live GateIpcServer scenario.
    let run_case = |tag: &str,
                    tainted: bool,
                    cancel_early: bool,
                    file_name: &str|
     -> (saebyeokd::ResidentDaemonSummary, PathBuf) {
        let case_dir = root.join(tag);
        let sandbox_dir = case_dir.join("sandbox");
        let state_dir = case_dir.join("state");
        fs::create_dir_all(&sandbox_dir).unwrap();
        fs::create_dir_all(&state_dir).unwrap();
        let agent_sock = case_dir.join("agent.sock");
        let approve_sock = case_dir.join("approve.sock");
        let ring_path = case_dir.join("ipc.ring");

        let gate_stop = Arc::new(AtomicBool::new(false));
        let gate_stop_bg = Arc::clone(&gate_stop);
        let gcfg = GateServerConfig::new(
            sandbox_dir.clone(),
            state_dir.clone(),
            agent_sock.clone(),
            approve_sock.clone(),
            [0x5Au8; 32],
        );
        let gate_thread =
            thread::spawn(move || run_gate_server_with_shutdown(&gcfg, Some(gate_stop_bg)));

        let g_deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(mut c) = GateSocketClient::connect_agent(&agent_sock, Duration::from_secs(1)) {
                if c.ping_status().is_ok() {
                    break;
                }
            }
            assert!(std::time::Instant::now() < g_deadline, "gate start timeout");
            thread::sleep(Duration::from_millis(20));
        }

        let ring_client = ring_path.clone();
        let dcfg = ResidentDaemonConfig {
            model_dir: model_dir.clone(),
            ipc_ring_path: ring_path,
            gate_agent_sock: Some(agent_sock.clone()),
            prefer_sim: true,
            max_seq_len: 128,
            max_requests: None,
            ..ResidentDaemonConfig::default()
        };
        let daemon_thread = thread::spawn(move || run_resident_daemon(&dcfg));

        let d_deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok((p, _)) = send_control_over_shared_ipc(
                &ring_client,
                &IpcControlPacket {
                    op: IpcControlOp::Ping,
                    request_id: 1,
                    max_new_tokens: 0,
                    temperature_milli: 0,
                    tainted: false,
                    use_sensory_ring: false,
                    prompt_utf8: String::new(),
                    image_path_utf8: String::new(),
                },
                Duration::from_secs(1),
            ) {
                if p.text_utf8.contains("\"gate_connected\":true") {
                    break;
                }
            }
            assert!(std::time::Instant::now() < d_deadline, "daemon start timeout");
            thread::sleep(Duration::from_millis(20));
        }

        let prompt = format!(
            "Execute mutation <action_mutate path=\"{file_name}\">stream_payload</action_mutate>"
        );
        let payload = IpcLargePromptPayload {
            request_id: 401,
            max_new_tokens: 8,
            temperature_milli: 0,
            top_p_milli: 1000,
            tainted,
            stream: true,
            enable_thinking: false,
            seed: None,
            model_id: "default".to_owned(),
            system_utf8: String::new(),
            prompt_utf8: prompt,
            stop_sequences: Vec::new(),
            tools_json: String::new(),
            tool_choice_utf8: String::new(),
            sensory_slots: Vec::new(),
        };
        let mut chunks = 0usize;
        send_large_prompt_stream_over_shared_ipc(
            &ring_client,
            &payload,
            Duration::from_secs(20),
            |d| {
                if !d.is_final {
                    chunks += 1;
                }
                !(cancel_early && chunks >= 1)
            },
        )
        .expect("streaming DHFR turn");

        let _ = send_control_over_shared_ipc(
            &ring_client,
            &IpcControlPacket {
                op: IpcControlOp::DaemonStop,
                request_id: 402,
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted: false,
                use_sensory_ring: false,
                prompt_utf8: String::new(),
                image_path_utf8: String::new(),
            },
            Duration::from_secs(10),
        )
        .expect("DaemonStop ok");

        let summary = daemon_thread
            .join()
            .expect("daemon join")
            .expect("daemon exit");
        gate_stop.store(true, Ordering::Release);
        let _ = gate_thread.join();
        (summary, sandbox_dir.join(file_name))
    };

    // Case 1: Clean untainted non-cancelled streaming DHFR -> Gate dispatched + file created + anchors recorded!
    let (s_ok, f_ok) = run_case("ok_stream", false, false, "stream_ok.txt");
    assert_eq!(s_ok.gate_actions_dispatched, 1, "streaming DHFR must invoke Gate");
    assert!(f_ok.is_file(), "Gate mutation must commit in sandbox");
    assert!(
        s_ok.sleep_anchors_recorded > 0,
        "untainted streaming DHFR must record sleep anchors"
    );

    // Case 2: Cancelled streaming DHFR -> Gate skipped + file NOT created + anchors skipped!
    let (s_cancel, f_cancel) = run_case("cancel_stream", false, true, "stream_cancel.txt");
    assert_eq!(
        s_cancel.gate_actions_dispatched, 0,
        "cancelled streaming DHFR must skip Gate execution"
    );
    assert!(!f_cancel.exists(), "cancelled streaming DHFR must not mutate sandbox");
    assert_eq!(
        s_cancel.sleep_anchors_recorded, 0,
        "cancelled streaming DHFR must skip sleep anchor recording"
    );

    // Case 3: Tainted streaming DHFR -> Gate enforces taint challenge + anchors skipped!
    let (s_taint, f_taint) = run_case("taint_stream", true, false, "stream_taint.txt");
    assert_eq!(s_taint.gate_actions_dispatched, 1);
    assert!(
        s_taint.gate_challenges_issued >= 1,
        "tainted streaming DHFR must trigger Gate challenge"
    );
    assert!(!f_taint.exists(), "tainted mutation must require approval");
    assert_eq!(
        s_taint.sleep_anchors_recorded, 0,
        "tainted streaming DHFR must NEVER record sleep anchors"
    );
}
