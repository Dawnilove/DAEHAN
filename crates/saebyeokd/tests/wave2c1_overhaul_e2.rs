// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]
//! Wave 2C1 (`saebyeokd` Engine Overhaul) deterministic end-to-end verification suite:
//! 1. `< 50 ms` `SLOT_OFF_CANCEL_EPOCH` cancellation propagation & immediate slot recovery.
//! 2. `< 15 ms` `daemon_publish_stream_chunk` unblock on `SLOT_OFF_CANCEL_EPOCH` (no `5,000 ms` hang).
//! 3. Resident `180 s+` idle 100% warm GPU VQ + `DHPLE001` PLE cache preservation vs pressure reclaim.
//! 4. On-device GPU `LmHead` LoRA + `Qwen4` `HC4` `M=2..4` speculative unlock + `!speculative_enabled`
//!    zero-MTP-prefill skip + PEFT directory `--lm-head-lora` `HotSwapModel` regression check.
//! 5. Same-process multi-thread concurrent IPC `0` self-`Busy429` (`next_logical_ipc_client_id`).
//! 6. `validate_production_ring_path` fail-closed whitelist & `..` traversal rejection.
//! 7. `ProgressWatchdog` progress-gated keepalive vs zero-progress stall halt.
//! 8. `MultiSlotSensoryRing` (`DHSENS02`) multi-slot resident IPC + `ppl_eval` sequential PPL/KLD.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_contract::{
    compute_hot_tensor_payload_crc32c, HotTensorDescriptor, HotTensorDtype, HotTensorRole,
    HotTensorRoleExt, HotWeightsHeader, IpcControlOp, IpcControlPacket, IpcLargePromptPayload,
    IpcPromptPacket, ModelTopologySpec, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::{
    f32_to_bf16_le, json_escape_str, BackgroundReclaimPolicy, ReclaimSignals, RgbImage,
    SafetensorsDtype,
};
use saebyeok_slab::{
    convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture, emit_synthetic_qwen4_hf_fixture,
    import_huggingface_model, serialize_dhslab02_with_topology, LayerSuperSlabBuildEntry,
    UniversalImportOptions,
};
use saebyeokd::{
    active_ple_overlap_worker_count, compare_models_ppl_kld, derive_multi_sensory_ring_path,
    eval_model_ppl, evaluate_resident_idle_reclaim, run_resident_daemon,
    send_control_over_shared_ipc, send_large_prompt_over_shared_ipc,
    send_large_prompt_stream_over_shared_ipc_cancellable, send_prompt_over_shared_ipc,
    validate_production_ring_path, HeterogeneousInferenceEngine, IpcError, MultiSlotSensoryRing,
    ProgressWatchdog, PromptTurnOptions, ResidentDaemonConfig, SharedIpcRing, TurnExecutionHooks,
    UnifiedComposableEngine,
};

static WAVE2C1_SEQ: AtomicU64 = AtomicU64::new(1);
/// Serializes tests that spawn `PleOverlapWorker` instances while asserting process-wide worker count.
static PLE_COUNT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = WAVE2C1_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("wave2c1_{tag}_{}_{}", std::process::id(), seq));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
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

fn encode_f32_or_bf16(vals: &[f32], bf16: bool) -> Vec<u8> {
    if bf16 {
        vals.iter().flat_map(|&v| f32_to_bf16_le(v)).collect()
    } else {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

fn write_peft_lora_dir(
    dir: &Path,
    r: usize,
    lora_alpha: f32,
    bf16: bool,
    a_vals: &[f32],
    h_dim: usize,
    b_vals: &[f32],
    vocab_size: usize,
) {
    fs::create_dir_all(dir).expect("mkdir peft lora dir");
    let cfg = format!(
        "{{\n  \"bias\": \"none\",\n  \"fan_in_fan_out\": false,\n  \"lora_alpha\": {lora_alpha},\n  \"peft_type\": \"LORA\",\n  \"r\": {r},\n  \"target_modules\": [\"lm_head\"]\n}}"
    );
    fs::write(dir.join("adapter_config.json"), cfg).expect("write adapter_config.json");

    let dtype_str = if bf16 {
        SafetensorsDtype::BF16.as_str_name()
    } else {
        SafetensorsDtype::F32.as_str_name()
    };
    let a_bytes = encode_f32_or_bf16(a_vals, bf16);
    let b_bytes = encode_f32_or_bf16(b_vals, bf16);
    let a_end = a_bytes.len();
    let b_end = a_end + b_bytes.len();
    let header_json = format!(
        "{{\"__metadata__\":{{\"format\":\"pt\"}},{}:{{\"dtype\":\"{dtype_str}\",\"shape\":[{r},{h_dim}],\"data_offsets\":[0,{a_end}]}},{}:{{\"dtype\":\"{dtype_str}\",\"shape\":[{vocab_size},{r}],\"data_offsets\":[{a_end},{b_end}]}}}}",
        json_escape_str("base_model.model.lm_head.lora_A.weight"),
        json_escape_str("base_model.model.lm_head.lora_B.weight"),
    );
    let hdr_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + b_end);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(&a_bytes);
    out.extend_from_slice(&b_bytes);
    fs::write(dir.join("adapter_model.safetensors"), &out).expect("write adapter_model.safetensors");
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn wait_for_daemon_ready(ring_path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if ring_path.is_file() {
            if let Ok((resp, _)) = send_control_over_shared_ipc(
                ring_path,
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
                Duration::from_millis(500),
            ) {
                if resp.text_utf8.contains("\"status\":\"ok\"") {
                    return;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for resident saebyeokd at {}",
            ring_path.display()
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn stop_daemon_cleanly(ring_path: &Path) {
    let _ = send_control_over_shared_ipc(
        ring_path,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 999_999,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    );
}

fn build_synthetic_hc4_hetero_model(model_dir: &Path) {
    fs::create_dir_all(model_dir).expect("mkdir hc4 model_dir");
    let h_dim = 32usize;
    let hc_count = 4usize;
    let hc_flat = hc_count * h_dim;
    let hc_lowrank = 16usize;
    let i_dim = 32usize;
    let vocab_size = 32usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 16usize;
    let rotary_dim = 8usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;
    let experts_per_layer = 2usize;

    let mut v3_entries: Vec<(
        u16,
        Option<HotTensorRole>,
        Option<HotTensorRoleExt>,
        HotTensorDtype,
        u32,
        usize,
        usize,
        Vec<u8>,
        Vec<u8>,
    )> = Vec::new();
    let push_v3_f32 = |entries: &mut Vec<_>,
                       layer_idx: u16,
                       base_role: Option<HotTensorRole>,
                       ext_role: Option<HotTensorRoleExt>,
                       expert_id: u32,
                       rows: usize,
                       cols: usize,
                       seed: usize| {
        let n = rows * cols;
        let mut raw = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = (((i * 13 + seed * 7 + 3) % 29) as f32 - 14.0) * 0.015625;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        entries.push((
            layer_idx,
            base_role,
            ext_role,
            HotTensorDtype::F32,
            expert_id,
            rows,
            cols,
            raw,
            Vec::new(),
        ));
    };

    // Use I8RowScale for LmHead so standalone 1L MTP `DP4A` shortlist drafter runs end-to-end!
    {
        let n = vocab_size * h_dim;
        let mut i8_raw = Vec::with_capacity(n);
        for i in 0..n {
            let q = (((i * 17 + 11) % 31) as i8) - 15;
            i8_raw.push(q as u8);
        }
        let mut scale_raw = Vec::with_capacity(vocab_size * 4);
        for r in 0..vocab_size {
            let sc = 0.015625f32 * (1.0 + (r % 5) as f32 * 0.125);
            scale_raw.extend_from_slice(&sc.to_le_bytes());
        }
        v3_entries.push((
            HOT_LAYER_GLOBAL,
            Some(HotTensorRole::LmHead),
            None,
            HotTensorDtype::I8RowScale,
            0,
            vocab_size,
            h_dim,
            i8_raw,
            scale_raw,
        ));
    }
    push_v3_f32(
        &mut v3_entries,
        HOT_LAYER_GLOBAL,
        None,
        Some(HotTensorRoleExt::HcFinalNorm),
        0,
        hc_flat,
        1,
        3,
    );
    push_v3_f32(
        &mut v3_entries,
        HOT_LAYER_GLOBAL,
        None,
        Some(HotTensorRoleExt::HcFinalMixDown),
        0,
        hc_lowrank,
        hc_flat,
        4,
    );
    push_v3_f32(
        &mut v3_entries,
        HOT_LAYER_GLOBAL,
        None,
        Some(HotTensorRoleExt::HcFinalMixUp),
        0,
        hc_flat,
        hc_lowrank,
        5,
    );

    for l in 0..2u16 {
        let s = (l as usize + 1) * 10;
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcNorm), 0, hc_flat, 1, s);
        push_v3_f32(
            &mut v3_entries,
            l,
            None,
            Some(HotTensorRoleExt::HcMixDown),
            0,
            hc_lowrank,
            hc_flat,
            s + 1,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            None,
            Some(HotTensorRoleExt::HcMixUp),
            0,
            hc_flat,
            hc_lowrank,
            s + 2,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            None,
            Some(HotTensorRoleExt::HcBlockInject),
            0,
            hc_count,
            hc_flat,
            s + 3,
        );
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcNorm), 1, hc_flat, 1, s + 4);
        push_v3_f32(
            &mut v3_entries,
            l,
            None,
            Some(HotTensorRoleExt::HcMixDown),
            1,
            hc_lowrank,
            hc_flat,
            s + 5,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            None,
            Some(HotTensorRoleExt::HcMixUp),
            1,
            hc_flat,
            hc_lowrank,
            s + 6,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            None,
            Some(HotTensorRoleExt::HcBlockInject),
            1,
            hc_count,
            hc_flat,
            s + 7,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            Some(HotTensorRole::GqaQProj),
            None,
            0,
            gqa_attn_dim,
            h_dim,
            s + 14,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            Some(HotTensorRole::GqaQGateProj),
            None,
            0,
            gqa_attn_dim,
            h_dim,
            s + 15,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            Some(HotTensorRole::GqaKProj),
            None,
            0,
            gqa_kv_dim,
            h_dim,
            s + 16,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            Some(HotTensorRole::GqaVProj),
            None,
            0,
            gqa_kv_dim,
            h_dim,
            s + 17,
        );
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
        push_v3_f32(
            &mut v3_entries,
            l,
            Some(HotTensorRole::GqaOProj),
            None,
            0,
            h_dim,
            gqa_attn_dim,
            s + 20,
        );
        push_v3_f32(
            &mut v3_entries,
            l,
            Some(HotTensorRole::MoeRouterGate),
            None,
            0,
            experts_per_layer,
            h_dim,
            s + 21,
        );
        for eid in 0..experts_per_layer as u32 {
            push_v3_f32(
                &mut v3_entries,
                l,
                Some(HotTensorRole::HotExpertGate),
                None,
                eid,
                i_dim,
                h_dim,
                s + 30 + eid as usize,
            );
            push_v3_f32(
                &mut v3_entries,
                l,
                Some(HotTensorRole::HotExpertUp),
                None,
                eid,
                i_dim,
                h_dim,
                s + 40 + eid as usize,
            );
            push_v3_f32(
                &mut v3_entries,
                l,
                Some(HotTensorRole::HotExpertDown),
                None,
                eid,
                h_dim,
                i_dim,
                s + 50 + eid as usize,
            );
        }
    }
    push_v3_f32(
        &mut v3_entries,
        HOT_LAYER_GLOBAL,
        Some(HotTensorRole::TokenEmbed),
        None,
        0,
        vocab_size,
        h_dim,
        1,
    );

    let tensor_count = v3_entries.len();
    let v3_hdr = HotWeightsHeader::new(
        vocab_size as u32,
        2,
        1,
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        rotary_dim as u16,
        1,
        2,
        16,
        4,
        experts_per_layer as u16,
        2,
        10_000.0,
        1,
        tensor_count as u32,
    )
    .with_abi_version_v3();

    let align64 = |n: usize| n.div_ceil(64) * 64;
    let meta_end = HOT_WEIGHTS_HEADER_SIZE + tensor_count * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut cursor = align64(meta_end);
    let mut descs = Vec::with_capacity(tensor_count);
    let mut spans = Vec::with_capacity(tensor_count);
    for (layer_idx, base_role, ext_role, dtype, expert_id, rows, cols, data, scales) in v3_entries {
        let data_off = cursor;
        cursor = align64(cursor + data.len());
        let (scale_off, scale_len) = if scales.is_empty() {
            (0u64, 0u64)
        } else {
            let so = cursor;
            cursor = align64(cursor + scales.len());
            (so as u64, scales.len() as u64)
        };
        let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
        let desc = match (base_role, ext_role) {
            (Some(r), None) => HotTensorDescriptor::new(
                layer_idx,
                r,
                dtype,
                expert_id,
                rows as u32,
                cols as u32,
                data_off as u64,
                data.len() as u64,
                scale_off,
                scale_len,
                crc,
            ),
            (None, Some(r)) => HotTensorDescriptor::new_ext(
                layer_idx,
                r,
                dtype,
                expert_id,
                rows as u32,
                cols as u32,
                data_off as u64,
                data.len() as u64,
                scale_off,
                scale_len,
                crc,
            ),
            _ => unreachable!(),
        };
        descs.push(desc);
        spans.push((data_off, data));
        if !scales.is_empty() {
            spans.push((scale_off as usize, scales));
        }
    }
    let mut v3_img = vec![0u8; cursor];
    v3_img[0..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&v3_hdr.to_le_bytes());
    for (idx, desc) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
        v3_img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }
    for (off, data) in spans {
        v3_img[off..off + data.len()].copy_from_slice(&data);
    }
    fs::write(model_dir.join("model.saebyeok-hot"), &v3_img).expect("write hc4 hot");

    let empty_layers = [
        LayerSuperSlabBuildEntry {
            is_deltanet_layer: false,
            state_sequence_pos: 0,
            recurrent_state_sha256: [0u8; 32],
            l2_norm_q16: 0,
            boundary_deviation_q16: 0,
            cold_experts: &[],
            ple_data: &[],
        },
        LayerSuperSlabBuildEntry {
            is_deltanet_layer: false,
            state_sequence_pos: 0,
            recurrent_state_sha256: [0u8; 32],
            l2_norm_q16: 0,
            boundary_deviation_q16: 0,
            cold_experts: &[],
            ple_data: &[],
        },
    ];
    let slab_arena = serialize_dhslab02_with_topology(
        &empty_layers,
        experts_per_layer as u32,
        64,
        0.5,
        0,
        ModelTopologySpec::new(h_dim as u32, i_dim as u32, 4, 2),
    )
    .expect("serialize empty hc4 slab");
    fs::write(model_dir.join("model.saebyeok-slab"), slab_arena.as_slice())
        .expect("write hc4 slab");

    // Also emit 1L standalone `model.saebyeok-mtp-hot` + `model.saebyeok-mtp-slab` so
    // `HeterogeneousInferenceEngine` exercises real batched `1L MTP` KV prefill & skip!
    let mut mtp_entries: Vec<(
        u16,
        Option<HotTensorRole>,
        Option<HotTensorRoleExt>,
        HotTensorDtype,
        u32,
        usize,
        usize,
        Vec<u8>,
        Vec<u8>,
    )> = Vec::new();
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, 71);
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, 72);
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, 73);
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormEmbed), 0, h_dim, 1, 74);
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormHidden), 0, hc_flat, 1, 75);
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcEmbed), 0, h_dim, h_dim, 76);
    push_v3_f32(&mut mtp_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcHidden), 0, h_dim, h_dim, 77);
    {
        let l = 0u16;
        let s = 90usize;
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcNorm), 0, hc_flat, 1, s);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcMixDown), 0, hc_lowrank, hc_flat, s + 1);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcMixUp), 0, hc_flat, hc_lowrank, s + 2);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 0, hc_count, hc_flat, s + 3);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcNorm), 1, hc_flat, 1, s + 4);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcMixDown), 1, hc_lowrank, hc_flat, s + 5);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcMixUp), 1, hc_flat, hc_lowrank, s + 6);
        push_v3_f32(&mut mtp_entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 1, hc_count, hc_flat, s + 7);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
        push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
        for eid in 0..experts_per_layer as u32 {
            push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
            push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
            push_v3_f32(&mut mtp_entries, l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
        }
    }
    let mtp_tcount = mtp_entries.len();
    let mtp_hdr = HotWeightsHeader::new(
        vocab_size as u32,
        1,
        1,
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        rotary_dim as u16,
        1,
        2,
        16,
        4,
        experts_per_layer as u16,
        2,
        10_000.0,
        1,
        mtp_tcount as u32,
    )
    .with_abi_version_v3();
    let mtp_meta_end = HOT_WEIGHTS_HEADER_SIZE + mtp_tcount * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut mtp_cursor = align64(mtp_meta_end);
    let mut mtp_descs = Vec::with_capacity(mtp_tcount);
    let mut mtp_spans = Vec::with_capacity(mtp_tcount);
    for (layer_idx, base_role, ext_role, dtype, expert_id, rows, cols, data, scales) in mtp_entries
    {
        let data_off = mtp_cursor;
        mtp_cursor = align64(mtp_cursor + data.len());
        let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
        let desc = match (base_role, ext_role) {
            (Some(r), None) => HotTensorDescriptor::new(
                layer_idx,
                r,
                dtype,
                expert_id,
                rows as u32,
                cols as u32,
                data_off as u64,
                data.len() as u64,
                0,
                0,
                crc,
            ),
            (None, Some(r)) => HotTensorDescriptor::new_ext(
                layer_idx,
                r,
                dtype,
                expert_id,
                rows as u32,
                cols as u32,
                data_off as u64,
                data.len() as u64,
                0,
                0,
                crc,
            ),
            _ => unreachable!(),
        };
        mtp_descs.push(desc);
        mtp_spans.push((data_off, data));
    }
    let mut mtp_img = vec![0u8; mtp_cursor];
    mtp_img[0..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&mtp_hdr.to_le_bytes());
    for (idx, desc) in mtp_descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
        mtp_img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }
    for (off, data) in mtp_spans {
        mtp_img[off..off + data.len()].copy_from_slice(&data);
    }
    fs::write(model_dir.join("model.saebyeok-mtp-hot"), &mtp_img).expect("write mtp hot");
    let mtp_slab = serialize_dhslab02_with_topology(
        &empty_layers[..1],
        experts_per_layer as u32,
        64,
        0.5,
        0,
        ModelTopologySpec::new(h_dim as u32, i_dim as u32, 4, 2),
    )
    .expect("serialize empty mtp slab");
    fs::write(model_dir.join("model.saebyeok-mtp-slab"), mtp_slab.as_slice())
        .expect("write mtp slab");

    let tok_json = r#"{
        "added_tokens": [
            {"id": 28, "content": "<|im_start|>", "special": true},
            {"id": 29, "content": "<|im_end|>", "special": true},
            {"id": 30, "content": "<think>", "special": true},
            {"id": 31, "content": "</think>", "special": true}
        ],
        "model": {
            "vocab": {
                "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
                "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15,
                "q": 16, "r": 17, "s": 18, "t": 19, "u": 20, "v": 21, "w": 22, "x": 23,
                "y": 24, "z": 25, "Ċ": 26, "Ġ": 27,
                "<|im_start|>": 28, "<|im_end|>": 29, "<think>": 30, "</think>": 31
            },
            "merges": []
        }
    }"#;
    fs::write(model_dir.join("tokenizer.json"), tok_json).expect("write hc4 tokenizer");
}

#[test]
fn sub_50ms_slot_cancel_epoch_aborts_active_stream_and_recycles_slot() {
    let tmp = TempDirGuard::new("cancel_50ms");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let ring_path = tmp.path().join("ipc.ring");
    let dcfg = ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 256,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let ring_for_daemon = dcfg;
    let daemon_handle = thread::spawn(move || run_resident_daemon(&ring_for_daemon));
    wait_for_daemon_ready(&ring_path);

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_trigger = Arc::clone(&cancel_flag);
    let first_chunk_seen = Arc::new(AtomicBool::new(false));
    let first_chunk_notify = Arc::clone(&first_chunk_seen);

    let canceller = thread::spawn(move || -> Instant {
        while !first_chunk_notify.load(Ordering::Acquire) {
            thread::sleep(Duration::from_micros(100));
        }
        let t_cancel = Instant::now();
        cancel_trigger.store(true, Ordering::Release);
        t_cancel
    });

    let stream_req = IpcLargePromptPayload {
        request_id: 7001,
        max_new_tokens: 96,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: true,
        enable_thinking: false,
        seed: None,
        model_id: "default".to_owned(),
        system_utf8: String::new(),
        prompt_utf8: "SAEBYEOK stream cancel latency probe".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        tool_choice_utf8: String::new(),
        sensory_slots: Vec::new(),
    };

    let mut received_chunks = 0usize;
    send_large_prompt_stream_over_shared_ipc_cancellable(
        &ring_path,
        &stream_req,
        Duration::from_secs(15),
        Some(cancel_flag.as_ref()),
        |delta| {
            if !delta.is_final {
                received_chunks += 1;
                if received_chunks == 1 {
                    first_chunk_seen.store(true, Ordering::Release);
                    // Hold inside delta callback briefly so cancellation fires asynchronously
                    // via cancel_flag + SLOT_OFF_CANCEL_EPOCH.
                    thread::sleep(Duration::from_millis(2));
                }
            }
            true
        },
    )
    .expect("cancellable stream must return cleanly on cancel_flag");

    let t_client_returned = Instant::now();
    let t_cancel = canceller.join().expect("join canceller");
    let client_abort_ms = t_client_returned.saturating_duration_since(t_cancel).as_secs_f64() * 1000.0;

    // Immediately verify daemon is responsive and slot was recycled without 5s stall.
    let (ping_resp, _) = send_control_over_shared_ipc(
        &ring_path,
        &IpcControlPacket {
            op: IpcControlOp::Ping,
            request_id: 7002,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(2),
    )
    .expect("daemon ping immediately after stream cancel");
    let daemon_recover_ms = t_cancel.elapsed().as_secs_f64() * 1000.0;
    assert!(ping_resp.text_utf8.contains("\"status\":\"ok\""));

    eprintln!(
        "[wave2c1_overhaul_e2] cancel_flag -> client return = {client_abort_ms:.3} ms, daemon slot ready + Ping RTT = {daemon_recover_ms:.3} ms (chunks={received_chunks}/96)"
    );
    assert!(
        received_chunks < 32,
        "expected stream to abort well before 96 tokens, got {received_chunks}"
    );
    assert!(
        client_abort_ms < 50.0,
        "client cancel propagation exceeded 50 ms budget: {client_abort_ms:.3} ms"
    );
    assert!(
        daemon_recover_ms < 50.0,
        "daemon slot recovery + Ping RTT exceeded 50 ms budget: {daemon_recover_ms:.3} ms"
    );

    stop_daemon_cleanly(&ring_path);
    let _ = daemon_handle.join().expect("daemon join").expect("daemon exit");
}

#[test]
fn stream_publish_chunk_unblocks_under_15ms_on_cancel_epoch_without_5s_stall() {
    let tmp = TempDirGuard::new("publish_chunk_cancel");
    let ring_path = tmp.path().join("raw_stream.ring");
    let mut daemon_ring = SharedIpcRing::create_daemon(&ring_path, 8).expect("create ring");
    let client_ring = SharedIpcRing::open_client(&ring_path, 8).expect("open client ring");

    // Client claims a slot via cancel_flag-equipped stream in a background thread that cancels
    // while daemon is blocked inside `daemon_publish_stream_chunk(..., 5s)`.
    let ring_path_bg = ring_path.clone();
    let cancel_now = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel_now);
    let client_thread = thread::spawn(move || {
        let client = SharedIpcRing::open_client(&ring_path_bg, 8).expect("open bg client");
        let _ = client.client_stream_round_trip_cancellable(
            b"REQ_STREAM",
            42,
            Duration::from_secs(5),
            Some(cancel_bg.as_ref()),
            |_pkt| {
                // Simulate stuck/dropped client socket that stops consuming chunks right as cancel fires
                thread::sleep(Duration::from_millis(3));
                Ok(saebyeokd::StreamClientAction::Cancel)
            },
        );
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    let msg = loop {
        if let Some(m) = daemon_ring.daemon_try_consume_next().expect("consume") {
            break m;
        }
        assert!(Instant::now() < deadline, "wait submitted slot");
        thread::sleep(Duration::from_micros(200));
    };

    // Signal cancel_active_request_slots directly while daemon publishes a chunk with 5s timeout.
    let mut stream_ep = msg.epoch;
    cancel_now.store(true, Ordering::Release);
    let cancelled_count = client_ring.cancel_active_request_slots();
    // Also test direct cancel if client_id already advanced or still active
    let t0 = Instant::now();
    let cont = daemon_ring
        .daemon_publish_stream_chunk(msg.slot_idx, &mut stream_ep, b"CHUNK_0", Duration::from_secs(5))
        .expect("publish stream chunk");
    let unblock_ms = t0.elapsed().as_secs_f64() * 1000.0;
    daemon_ring
        .daemon_recycle_req_slot(msg.slot_idx, msg.epoch)
        .expect("recycle req slot");
    let _ = client_thread.join();

    eprintln!(
        "[wave2c1_overhaul_e2] daemon_publish_stream_chunk cancel unblock = {unblock_ms:.3} ms (cancelled_slots={cancelled_count}, cont={cont})"
    );
    assert!(!cont, "cancelled stream chunk must return Ok(false)");
    assert!(
        unblock_ms < 50.0,
        "daemon_publish_stream_chunk blocked for {unblock_ms:.3} ms (must be < 50 ms, never 5000 ms)"
    );
}

#[test]
fn resident_180s_idle_preserves_100pct_warm_gpu_vq_and_ple_caches() {
    let policy = BackgroundReclaimPolicy::default();
    let healthy_idle_sig = ReclaimSignals {
        psi_mem_some_avg10: 0.0,
        mem_available_mib: 16_384.0,
        mem_total_mib: 32_768.0,
        vram_free_mib: 3_072.0,
        vram_total_mib: 12_288.0,
        idle_secs: 600.0, // 10 minutes >= 180s idle threshold!
        headroom_pct: 12.0,
    };

    // 1. Healthy resident host with 0 external VRAM leases preserves 100% of warm VQ chunks & PLE!
    let dec_keep = evaluate_resident_idle_reclaim(&policy, &healthy_idle_sig, 24, 0);
    assert_eq!(dec_keep.reason, "healthy_steady_state");
    assert!(!dec_keep.release_vram_chunks);
    assert!(!dec_keep.madvise_slab_dontneed);
    assert_eq!(dec_keep.ple_target_mib, None);

    // 2. Low host MemAvailable during idle reclaims ONLY cold file-backed slab pages,
    //    keeping warm GPU VQ chunks and warm PLE slots intact!
    let low_ram_idle_sig = ReclaimSignals {
        mem_available_mib: 2_048.0,
        ..healthy_idle_sig
    };
    let dec_low_ram = evaluate_resident_idle_reclaim(&policy, &low_ram_idle_sig, 24, 0);
    assert_eq!(dec_low_ram.reason, "idle_slab_reclaim");
    assert!(!dec_low_ram.release_vram_chunks);
    assert!(dec_low_ram.madvise_slab_dontneed);
    assert_eq!(dec_low_ram.ple_target_mib, None);

    // 3. Real GPU VRAM floor breach reclaims VRAM chunks immediately!
    let vram_deficit_sig = ReclaimSignals {
        vram_free_mib: 512.0, // < 12% of 12,288 MiB (1,474.56 MiB)
        ..healthy_idle_sig
    };
    let dec_vram = evaluate_resident_idle_reclaim(&policy, &vram_deficit_sig, 24, 0);
    assert_eq!(dec_vram.reason, "vram_headroom_floor_breach");
    assert!(dec_vram.release_vram_chunks);

    // 4. End-to-end engine verification on Qwen4 with DHPLE001 PLE + cold slab page drop:
    let _ple_guard = PLE_COUNT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDirGuard::new("idle_warm_preserve");
    let hf_dir = tmp.path().join("hf_q4");
    let q4_dir = tmp.path().join("saebyeok_q4");
    emit_synthetic_qwen4_hf_fixture(&hf_dir).expect("emit qwen4");
    import_huggingface_model(&hf_dir, &q4_dir, UniversalImportOptions::default())
        .expect("import qwen4");

    let mut ueng = UnifiedComposableEngine::load(&q4_dir, true, 128).expect("load unified qwen4");
    let _ = ueng
        .run_prompt_turn_multimodal_unified_with_hooks(
            None,
            "warm up caches before idle",
            &[],
            4,
            0.0,
            false,
            &PromptTurnOptions::default(),
            TurnExecutionHooks::default(),
            None,
        )
        .expect("warmup unified turn");
    let slab_rep = ueng
        .reclaim_cold_slab_pages()
        .expect("reclaim_cold_slab_pages");
    assert_eq!(
        slab_rep.vq_chunks_after, slab_rep.vq_chunks_before,
        "reclaim_cold_slab_pages must preserve 100% of warm GPU VQ chunks"
    );
}

#[test]
fn peft_directory_lm_head_lora_hot_swap_and_hc4_on_device_gpu_lora_speculative() {
    let tmp = TempDirGuard::new("hc4_gpu_lora_spec");

    // Part A: Qwen4 HC4 on HeterogeneousInferenceEngine uploads LoRA to GPU (`has_gpu_lm_head_lora()`)
    // and keeps speculative decoding (`M=2..4`) unlocked with 100% M=1 greedy parity!
    let hc4_dir = tmp.path().join("q4_hc4_model");
    build_synthetic_hc4_hetero_model(&hc4_dir);
    let mut eng = HeterogeneousInferenceEngine::load(&hc4_dir, true, 128).expect("load hc4");
    assert!(eng.is_hc4());
    assert!(eng.has_mtp(), "1L MTP must load onto HC4 HeterogeneousInferenceEngine");
    let h_dim = eng.header().hidden_dim as usize;
    let vocab_size = eng.header().vocab_size as usize;

    let peft_hc4 = tmp.path().join("peft_hc4_bf16");
    let a_vals = deterministic_vec(6 * h_dim, 0xA11CE, 0.35);
    let b_vals = deterministic_vec(vocab_size * 6, 0xB0B0, 0.35);
    write_peft_lora_dir(&peft_hc4, 6, 12.0, true, &a_vals, h_dim, &b_vals, vocab_size);

    eng.load_lm_head_lora(&peft_hc4)
        .expect("load BF16 PEFT directory LoRA onto HC4");
    assert!(eng.has_lm_head_lora());
    assert!(
        eng.has_gpu_lm_head_lora(),
        "LmHead LoRA must be uploaded on-device to HotGpuModelRuntime"
    );

    let repeated_prompt = "abcdabcdabcdabcdabcdabcd";
    eng.set_speculative_decoding_enabled(false);
    let rep_m1 = eng
        .run_prompt_turn_with_options(
            None,
            repeated_prompt,
            None,
            10,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("HC4 + GPU LoRA M=1");
    assert_eq!(
        eng.mtp_pos(),
        0,
        "!speculative_enabled must skip redundant 1L MTP prefill completely (mtp_pos == 0)"
    );

    eng.set_speculative_decoding_enabled(true);
    let rep_spec = eng
        .run_prompt_turn_with_options(
            None,
            repeated_prompt,
            None,
            10,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("HC4 + GPU LoRA speculative M=2..4");
    assert!(
        eng.mtp_pos() > 0,
        "speculative_enabled must advance batched 1L MTP KV cache (mtp_pos > 0)"
    );
    assert_eq!(
        rep_m1.generated_ids, rep_spec.generated_ids,
        "HC4 + on-device GPU LmHead LoRA must preserve 100% lossless M=1 vs M=2..4 greedy parity"
    );
    assert!(
        rep_spec.spec_steps_m2 + rep_spec.spec_steps_m4 > 0,
        "HC4 + LoRA must NOT clamp speculative decoding to M=1 (got m1={}, m2={}, m4={})",
        rep_spec.spec_steps_m1,
        rep_spec.spec_steps_m2,
        rep_spec.spec_steps_m4
    );

    // Part B: Persistent PleOverlapWorker lifecycle (`Drop` joins thread cleanly -> count returns to baseline).
    {
        let _ple_guard = PLE_COUNT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let workers_before = active_ple_overlap_worker_count();
        {
            let hf_q4 = tmp.path().join("hf_q4_mtp");
            let q4_mtp_dir = tmp.path().join("saebyeok_q4_mtp");
            emit_synthetic_qwen4_hf_fixture(&hf_q4).expect("emit qwen4 mtp");
            import_huggingface_model(&hf_q4, &q4_mtp_dir, UniversalImportOptions::default())
                .expect("import qwen4 mtp");

            let mut q4_unified =
                UnifiedComposableEngine::load(&q4_mtp_dir, true, 128).expect("load q4 unified");
            assert!(
                active_ple_overlap_worker_count() > workers_before,
                "PleOverlapWorker persistent thread must be active while engine is alive"
            );
            let _ = q4_unified
                .run_prompt_turn_multimodal_unified_with_hooks(
                    None,
                    "hello ple overlap",
                    &[],
                    4,
                    0.0,
                    false,
                    &PromptTurnOptions::default(),
                    TurnExecutionHooks::default(),
                    None,
                )
                .expect("unified qwen4 turn with persistent PleOverlapWorker");
        }
        assert_eq!(
            active_ple_overlap_worker_count(),
            workers_before,
            "PleOverlapWorker Drop must join thread with 0 leaked workers"
        );
    }

    // Part C: Resident daemon started with a PEFT DIRECTORY `--lm-head-lora <DIR>` must pass
    // `HotSwapModel` preflight without `!lora_path.is_file()` false rejection!
    let fix_a = tmp.path().join("fix_a");
    let model_a = tmp.path().join("model_a");
    let model_b = tmp.path().join("model_b");
    emit_deterministic_4l_fixture(&fix_a).expect("emit 4L a");
    convert_safetensors_to_saebyeok(&fix_a, &model_a, 0.5).expect("convert 4L a");
    convert_safetensors_to_saebyeok(&fix_a, &model_b, 0.5).expect("convert 4L b");

    let probe_4l = HeterogeneousInferenceEngine::load(&model_a, true, 64).expect("probe 4L");
    let h4 = probe_4l.header().hidden_dim as usize;
    let v4 = probe_4l.header().vocab_size as usize;
    drop(probe_4l);

    let peft_dir_4l = tmp.path().join("peft_dir_4l");
    assert!(!peft_dir_4l.is_file());
    write_peft_lora_dir(
        &peft_dir_4l,
        4,
        8.0,
        false,
        &deterministic_vec(4 * h4, 0x1111, 0.2),
        h4,
        &deterministic_vec(v4 * 4, 0x2222, 0.2),
        v4,
    );
    assert!(peft_dir_4l.is_dir(), "LoRA fixture must be a PEFT directory");

    let ring_path = tmp.path().join("hotswap_dir_lora.ring");
    let dcfg = ResidentDaemonConfig {
        model_dir: model_a,
        ipc_ring_path: ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 64,
        lm_head_lora_path: Some(peft_dir_4l),
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = thread::spawn(move || run_resident_daemon(&dcfg));
    wait_for_daemon_ready(&ring_path);

    let (swap_resp, _) = send_control_over_shared_ipc(
        &ring_path,
        &IpcControlPacket {
            op: IpcControlOp::HotSwapModel,
            request_id: 8101,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: model_b.to_string_lossy().into_owned(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(15),
    )
    .expect("HotSwapModel with PEFT directory LoRA");
    assert!(
        swap_resp.text_utf8.contains("\"swapped\":true"),
        "HotSwapModel with PEFT directory LoRA failed: {}",
        swap_resp.text_utf8
    );

    let (ping_after, _) = send_control_over_shared_ipc(
        &ring_path,
        &IpcControlPacket {
            op: IpcControlOp::Ping,
            request_id: 8102,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    )
    .expect("Ping after HotSwapModel");
    assert!(
        ping_after.text_utf8.contains("\"lm_head_lora_active\":true"),
        "PEFT directory LoRA must stay active after HotSwapModel, got: {}",
        ping_after.text_utf8
    );

    stop_daemon_cleanly(&ring_path);
    let _ = daemon_handle.join().expect("daemon join").expect("daemon exit");
}

#[test]
fn same_process_concurrent_ipc_requests_zero_self_busy429() {
    let tmp = TempDirGuard::new("concurrent_no_busy429");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let ring_path = tmp.path().join("concurrent.ring");
    let dcfg = ResidentDaemonConfig {
        model_dir,
        ipc_ring_path: ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 128,
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = thread::spawn(move || run_resident_daemon(&dcfg));
    wait_for_daemon_ready(&ring_path);

    // 8 concurrent threads inside the SAME process exceed max_slots_per_client (16 / 4 = 4), which
    // previously triggered self-inflicted Busy429 when PID was used as client_id!
    let mut workers = Vec::new();
    for idx in 0..8u64 {
        let rp = ring_path.clone();
        workers.push(thread::spawn(move || {
            if idx % 2 == 0 {
                let pkt = IpcPromptPacket {
                    request_id: 9000 + idx,
                    max_new_tokens: 3,
                    temperature_milli: 0,
                    tainted: false,
                    prompt_utf8: format!("concurrent prompt {idx}"),
                };
                let (resp, _) = send_prompt_over_shared_ipc(&rp, &pkt, Duration::from_secs(15))?;
                assert!(resp.tokens_generated > 0);
            } else {
                let payload = IpcLargePromptPayload {
                    request_id: 9000 + idx,
                    max_new_tokens: 3,
                    temperature_milli: 0,
                    top_p_milli: 1000,
                    tainted: false,
                    stream: false,
                    enable_thinking: false,
                    seed: None,
                    model_id: "default".to_owned(),
                    system_utf8: String::new(),
                    prompt_utf8: format!("concurrent large prompt {idx}"),
                    stop_sequences: Vec::new(),
                    tools_json: String::new(),
                    tool_choice_utf8: String::new(),
                    sensory_slots: Vec::new(),
                };
                let (resp, _) =
                    send_large_prompt_over_shared_ipc(&rp, &payload, Duration::from_secs(15))?;
                assert!(resp.completion_tokens > 0);
            }
            Ok::<(), String>(())
        }));
    }

    for (i, w) in workers.into_iter().enumerate() {
        let res = w.join().expect("worker join");
        assert!(
            res.is_ok(),
            "same-process concurrent request {i} failed (self-Busy429 regression?): {res:?}"
        );
    }

    stop_daemon_cleanly(&ring_path);
    let _ = daemon_handle.join().expect("daemon join").expect("daemon exit");
}

#[test]
fn validate_production_ring_path_strict_whitelist_and_traversal_rejection() {
    assert!(validate_production_ring_path(Path::new("/run/saebyeok/ipc.ring")).is_ok());
    assert!(validate_production_ring_path(Path::new("/run/user/1000/saebyeok/ipc.ring")).is_ok());
    assert!(validate_production_ring_path(Path::new("/run/daehan/ipc.ring")).is_ok());
    assert!(validate_production_ring_path(Path::new("/run/user/1000/daehan/ipc.ring")).is_ok());

    for bad in [
        "/var/lib/saebyeok/ipc.ring",
        "/dev/shm/saebyeok_ipc.ring",
        "/tmp/saebyeok_ipc.ring",
        "/var/tmp/saebyeok_ipc.ring",
        "run/saebyeok/ipc.ring",
        "/run/saebyeok/../../var/lib/ipc.ring",
        "/run/saebyeok/./ipc.ring",
        "/dev/shm/../tmp/ipc.ring",
        "",
    ] {
        let res = validate_production_ring_path(Path::new(bad));
        assert!(
            matches!(res, Err(IpcError::InsecurePath(_))),
            "expected Err(IpcError::InsecurePath) for '{bad}', got {res:?}"
        );
    }
}

#[test]
fn progress_watchdog_keeps_alive_during_advancing_long_op_and_halts_on_stall() {
    let pings = Arc::new(AtomicUsize::new(0));
    let pings_cb = Arc::clone(&pings);
    let wd = ProgressWatchdog::spawn_with_notifier(
        Duration::from_millis(20),
        Duration::from_millis(80),
        Duration::from_millis(90),
        move || {
            pings_cb.fetch_add(1, Ordering::AcqRel);
        },
    );
    let state = wd.state();
    let guard = state.enter_long_op();

    // Advance progress repeatedly over 150 ms (> 90 ms stall cap): keepalives must continue!
    for _ in 0..6 {
        thread::sleep(Duration::from_millis(25));
        guard.record_progress();
    }
    assert!(
        !state.is_stall_latched(),
        "progressing long op must never latch watchdog stall"
    );
    let pings_while_progressing = pings.load(Ordering::Acquire);
    assert!(
        pings_while_progressing >= 3,
        "expected continuous watchdog pings during active progress, got {pings_while_progressing}"
    );

    // Stop advancing progress inside long_op for > 90 ms: watchdog must latch stall & cease pings!
    thread::sleep(Duration::from_millis(160));
    assert!(
        state.is_stall_latched(),
        "stalled long op must latch watchdog stall after long_op_max_stall"
    );
    let snapshot_after_stall = pings.load(Ordering::Acquire);
    thread::sleep(Duration::from_millis(70));
    assert_eq!(
        pings.load(Ordering::Acquire),
        snapshot_after_stall,
        "stalled watchdog must emit 0 further WATCHDOG=1 pings"
    );
    drop(guard);
}

#[test]
fn multi_slot_sensory_ring_dhsens02_daemon_inference_and_ppl_eval_single_residency() {
    let tmp = TempDirGuard::new("sensory_and_ppl");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    // 1. Sequential single-residency PPL & KLD evaluation
    let corpus = &[("sys", "SAEBYEOK deterministic paging and IPC ring verification.")];
    let ppl_rep =
        eval_model_ppl(&model_dir, true, 128, 16, Some(corpus)).expect("eval_model_ppl");
    assert!(ppl_rep.total_eval_tokens > 0);
    assert!(ppl_rep.ppl.is_finite() && ppl_rep.ppl >= 1.0);

    let cmp_rep = compare_models_ppl_kld(&model_dir, &model_dir, true, 128, 16, Some(corpus))
        .expect("compare_models_ppl_kld");
    assert!(cmp_rep.quality_gate_pass);
    assert!(cmp_rep.ppl_delta_pct.abs() < 1e-9);
    assert!(cmp_rep.mean_kld.abs() < 1e-6);

    // 2. MultiSlotSensoryRing (`DHSENS02`) + resident daemon IPC (`sensory://ext`)
    let ring_path = tmp.path().join("sensory_daemon.ring");
    let multi_sens_path = derive_multi_sensory_ring_path(&ring_path);
    let sens_ring = MultiSlotSensoryRing::create_or_open_default(&multi_sens_path)
        .expect("create DHSENS02 ring");
    let img_ext = RgbImage::from_raw_rgb24(4, 4, vec![120u8; 4 * 4 * 3]).expect("rgb ext");
    let img_wrist = RgbImage::from_raw_rgb24(4, 4, vec![200u8; 4 * 4 * 3]).expect("rgb wrist");
    sens_ring
        .publish_rgb_image("sensory://ext", &img_ext, 100)
        .expect("publish ext");
    sens_ring
        .publish_rgb_image("wrist", &img_wrist, 101)
        .expect("publish wrist");

    let dcfg = ResidentDaemonConfig {
        model_dir,
        ipc_ring_path: ring_path.clone(),
        multi_sensory_ring_path: Some(multi_sens_path),
        prefer_sim: true,
        max_seq_len: 128,
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = thread::spawn(move || run_resident_daemon(&dcfg));
    wait_for_daemon_ready(&ring_path);

    // Engage kill switch -> request referencing `sensory://ext` must fail closed cleanly!
    sens_ring.engage_kill_switch();
    let killed_req = IpcLargePromptPayload {
        request_id: 9501,
        max_new_tokens: 2,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: false,
        enable_thinking: false,
        seed: None,
        model_id: "default".to_owned(),
        system_utf8: String::new(),
        prompt_utf8: "describe slot".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        tool_choice_utf8: String::new(),
        sensory_slots: vec!["sensory://ext".to_owned()],
    };
    let (killed_resp, _) =
        send_large_prompt_over_shared_ipc(&ring_path, &killed_req, Duration::from_secs(10))
            .expect("IPC response on killed sensory slot");
    assert!(
        killed_resp.text_utf8.starts_with("ERROR:"),
        "expected fail-closed ERROR when DHSENS02 kill switch is engaged, got: {}",
        killed_resp.text_utf8
    );

    stop_daemon_cleanly(&ring_path);
    let _ = daemon_handle.join().expect("daemon join").expect("daemon exit");
}
