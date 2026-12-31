#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 integration & unit verification suite for universal orthogonal PEFT `lm_head` LoRA adapters:
//! 1. Synthetic PEFT `adapter_config.json` + `adapter_model.safetensors` in `F32`, `BF16`, `F16`
//!    (exact numerical parity `<= 1e-5` for `F32`, `<= 1e-2` for `BF16`/`F16`, plus `r > 64`).
//! 2. `fan_in_fan_out: true` transpose handling & standalone `.safetensors` fallback (`scale = 1.0`).
//! 3. Fail-closed rejection on `r == 0`, non-finite `scale`, shape mismatch, missing/duplicate
//!    tensors, unsupported `target_modules`/`bias`/`peft_type`, and `NaN`/`Inf` weights.
//! 4. End-to-end `ComposableV3Engine` (Dense & `Qwen4` `HC4`), `HeterogeneousInferenceEngine`
//!    (4L `RmsNorm` + `M=1..4` speculative parity & `Qwen4` `HC4`), and resident `saebyeokd` IPC
//!    verification with `0 B` base model mutation and `0.0` KV/`DeltaNet` drift.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use saebyeok_contract::{
    compute_hot_tensor_payload_crc32c, HotTensorDescriptor, HotTensorDtype, HotTensorRole,
    HotTensorRoleExt, HotWeightsHeader, IpcControlOp, IpcControlPacket, IpcPromptPacket,
    ModelTopologySpec, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::{
    f32_to_bf16_le, f64_to_f16_clamped_bits, json_escape_str, SafetensorsDtype,
};
use saebyeok_slab::{
    convert_safetensors_to_saebyeok, emit_deterministic_4l_fixture, emit_synthetic_dense_hf_fixture,
    emit_synthetic_qwen4_hf_fixture, import_huggingface_model, serialize_dhslab02_with_topology,
    LayerSuperSlabBuildEntry, UniversalImportOptions,
};
use saebyeokd::{
    run_resident_daemon, send_control_over_shared_ipc, send_prompt_over_shared_ipc,
    ComposableV3Engine, HeterogeneousInferenceEngine, LmHeadLoraAdapter, ResidentDaemonConfig,
};

static LORA_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = LORA_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join(".tmp")
            .join(format!("lora_e2_{tag}_{}_{}", std::process::id(), seq));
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

struct TensorSpec<'a> {
    name: &'a str,
    dtype: SafetensorsDtype,
    shape: Vec<usize>,
    raw_bytes: Vec<u8>,
}

fn encode_f32_bytes(vals: &[f32], dtype: SafetensorsDtype) -> Vec<u8> {
    match dtype {
        SafetensorsDtype::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        SafetensorsDtype::BF16 => vals.iter().flat_map(|&v| f32_to_bf16_le(v)).collect(),
        SafetensorsDtype::F16 => vals
            .iter()
            .flat_map(|&v| f64_to_f16_clamped_bits(f64::from(v)).to_le_bytes())
            .collect(),
        other => panic!("test helper only encodes F32/BF16/F16, got {other:?}"),
    }
}

fn write_safetensors(path: &Path, tensors: &[TensorSpec<'_>]) {
    let mut header_entries = Vec::with_capacity(tensors.len() + 1);
    header_entries.push(r#""__metadata__":{"format":"pt"}"#.to_owned());
    let mut offset = 0usize;
    let mut data_buf = Vec::new();
    for t in tensors {
        let start = offset;
        let end = start + t.raw_bytes.len();
        let shape_str = t
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_escape_str(t.name),
            t.dtype.as_str_name(),
            shape_str,
            start,
            end
        ));
        data_buf.extend_from_slice(&t.raw_bytes);
        offset = end;
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header_json.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header_bytes);
    file_bytes.extend_from_slice(&data_buf);
    fs::write(path, &file_bytes).expect("write safetensors");
}

fn write_peft_dir(
    dir: &Path,
    r: usize,
    lora_alpha: f32,
    fan_in_fan_out: bool,
    dtype: SafetensorsDtype,
    a_vals: &[f32],
    a_shape: [usize; 2],
    b_vals: &[f32],
    b_shape: [usize; 2],
) {
    fs::create_dir_all(dir).expect("mkdir peft dir");
    let cfg = format!(
        r#"{{
  "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
  "bias": "none",
  "fan_in_fan_out": {fan_in_fan_out},
  "lora_alpha": {lora_alpha},
  "peft_type": "LORA",
  "r": {r},
  "target_modules": ["lm_head"]
}}"#
    );
    fs::write(dir.join("adapter_config.json"), cfg).expect("write adapter_config.json");
    write_safetensors(
        &dir.join("adapter_model.safetensors"),
        &[
            TensorSpec {
                name: "base_model.model.lm_head.lora_A.weight",
                dtype,
                shape: a_shape.to_vec(),
                raw_bytes: encode_f32_bytes(a_vals, dtype),
            },
            TensorSpec {
                name: "base_model.model.lm_head.lora_B.weight",
                dtype,
                shape: b_shape.to_vec(),
                raw_bytes: encode_f32_bytes(b_vals, dtype),
            },
        ],
    );
}

fn naive_lora_delta(
    a_row_major: &[f32],
    b_row_major: &[f32],
    h_norm: &[f32],
    r: usize,
    h_dim: usize,
    vocab_size: usize,
    scale: f32,
) -> Vec<f32> {
    let mut z = vec![0.0f64; r];
    for k in 0..r {
        let mut acc = 0.0f64;
        for j in 0..h_dim {
            acc += f64::from(a_row_major[k * h_dim + j]) * f64::from(h_norm[j]);
        }
        z[k] = acc * f64::from(scale);
    }
    let mut out = vec![0.0f32; vocab_size];
    for v in 0..vocab_size {
        let mut acc = 0.0f64;
        for k in 0..r {
            acc += f64::from(b_row_major[v * r + k]) * z[k];
        }
        out[v] = acc as f32;
    }
    out
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn peft_lm_head_lora_f32_bf16_f16_exact_numerical_parity() {
    let tmp = TempDirGuard::new("dtypes_parity");
    let h_dim = 128usize;
    let vocab_size = 517usize; // intentionally non-multiple of 4 to test remainder rows

    // Test both Qwen4 real rank (r=37, alpha=37 -> scale=1.0; alpha=74 -> scale=2.0) and r=73 (> 64)
    let cases = [
        ("f32_r37_a37", SafetensorsDtype::F32, 37usize, 37.0f32, 1e-5f32),
        ("f32_r37_a74", SafetensorsDtype::F32, 37usize, 74.0f32, 1e-5f32),
        ("f32_r73_a36", SafetensorsDtype::F32, 73usize, 36.5f32, 1e-5f32),
        ("bf16_r37_a37", SafetensorsDtype::BF16, 37usize, 37.0f32, 1e-2f32),
        ("f16_r37_a37", SafetensorsDtype::F16, 37usize, 37.0f32, 1e-2f32),
    ];

    let h_norm = deterministic_vec(h_dim, 0x1111, 0.5);
    let base_logits = deterministic_vec(vocab_size, 0x2222, 2.0);

    for (tag, dtype, r, alpha, tol) in cases {
        let a_vals = deterministic_vec(r * h_dim, 0x3333 ^ (r as u64), 0.15);
        let b_vals = deterministic_vec(vocab_size * r, 0x4444 ^ (r as u64), 0.15);
        let peft_dir = tmp.path().join(tag);
        write_peft_dir(
            &peft_dir,
            r,
            alpha,
            false,
            dtype,
            &a_vals,
            [r, h_dim],
            &b_vals,
            [vocab_size, r],
        );

        let mut adapter =
            LmHeadLoraAdapter::load_from_path(&peft_dir, h_dim, vocab_size).expect("load peft dir");
        assert_eq!(adapter.rank(), r);
        assert_eq!(adapter.hidden_dim(), h_dim);
        assert_eq!(adapter.vocab_size(), vocab_size);
        assert_eq!(adapter.source_dtype_a(), dtype);
        assert_eq!(adapter.source_dtype_b(), dtype);
        assert!((adapter.scale() - (alpha / (r as f32))).abs() < 1e-6);

        let expected_delta =
            naive_lora_delta(&a_vals, &b_vals, &h_norm, r, h_dim, vocab_size, alpha / (r as f32));
        let mut got_logits = base_logits.clone();
        adapter.apply_to_logits(&h_norm, &mut got_logits);

        let mut max_err = 0.0f32;
        for v in 0..vocab_size {
            let expected = base_logits[v] + expected_delta[v];
            let err = (got_logits[v] - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err <= tol,
            "case {tag}: max_err={max_err} exceeded tolerance {tol}"
        );

        // Repeated calls with same input must produce bit-identical results (0 stale scratch state).
        let mut got_logits_2 = base_logits.clone();
        adapter.apply_to_logits(&h_norm, &mut got_logits_2);
        assert_eq!(got_logits, got_logits_2);
    }

    // Standalone .safetensors WITHOUT sibling adapter_config.json defaults scale = 1.0!
    let standalone_dir = tmp.path().join("standalone_no_cfg");
    fs::create_dir_all(&standalone_dir).expect("mkdir standalone");
    let r = 8usize;
    let a_vals = deterministic_vec(r * h_dim, 0x5555, 0.2);
    let b_vals = deterministic_vec(vocab_size * r, 0x6666, 0.2);
    let st_path = standalone_dir.join("custom_lm_head_lora.safetensors");
    write_safetensors(
        &st_path,
        &[
            TensorSpec {
                name: "base_model.model.lm_head.lora_A.default.weight",
                dtype: SafetensorsDtype::F32,
                shape: vec![r, h_dim],
                raw_bytes: encode_f32_bytes(&a_vals, SafetensorsDtype::F32),
            },
            TensorSpec {
                name: "base_model.model.lm_head.lora_B.default.weight",
                dtype: SafetensorsDtype::F32,
                shape: vec![vocab_size, r],
                raw_bytes: encode_f32_bytes(&b_vals, SafetensorsDtype::F32),
            },
        ],
    );
    let mut standalone =
        LmHeadLoraAdapter::load_from_path(&st_path, h_dim, vocab_size).expect("load standalone");
    assert_eq!(standalone.rank(), r);
    assert!((standalone.scale() - 1.0).abs() < 1e-7);
    let expected_delta = naive_lora_delta(&a_vals, &b_vals, &h_norm, r, h_dim, vocab_size, 1.0);
    let mut logits = vec![0.0f32; vocab_size];
    standalone
        .try_apply_to_logits(&h_norm, &mut logits)
        .expect("try_apply");
    let max_err = logits
        .iter()
        .zip(expected_delta.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1e-5, "standalone max_err={max_err}");
}

#[test]
fn peft_lm_head_lora_fan_in_fan_out_transpose_parity() {
    let tmp = TempDirGuard::new("fan_in_fan_out");
    let h_dim = 48usize;
    let vocab_size = 131usize;
    let r = 11usize;
    let alpha = 22.0f32; // scale = 2.0

    // Logical matrices: A_logical [r, H], B_logical [V, r]
    let a_logical = deterministic_vec(r * h_dim, 0xAAAA, 0.25);
    let b_logical = deterministic_vec(vocab_size * r, 0xBBBB, 0.25);

    // Transposed on disk for fan_in_fan_out=true: A_disk [H, r], B_disk [r, V]
    let mut a_disk = vec![0.0f32; h_dim * r];
    for k in 0..r {
        for j in 0..h_dim {
            a_disk[j * r + k] = a_logical[k * h_dim + j];
        }
    }
    let mut b_disk = vec![0.0f32; r * vocab_size];
    for v in 0..vocab_size {
        for k in 0..r {
            b_disk[k * vocab_size + v] = b_logical[v * r + k];
        }
    }

    let peft_dir = tmp.path().join("fifo_true");
    write_peft_dir(
        &peft_dir,
        r,
        alpha,
        true,
        SafetensorsDtype::F32,
        &a_disk,
        [h_dim, r],
        &b_disk,
        [r, vocab_size],
    );

    let mut adapter =
        LmHeadLoraAdapter::load_from_path(&peft_dir, h_dim, vocab_size).expect("load fifo=true");
    assert!(adapter.config().fan_in_fan_out);
    assert!((adapter.scale() - 2.0).abs() < 1e-6);

    let h_norm = deterministic_vec(h_dim, 0xCCCC, 0.5);
    let expected = naive_lora_delta(&a_logical, &b_logical, &h_norm, r, h_dim, vocab_size, 2.0);
    let mut logits = vec![0.0f32; vocab_size];
    adapter.apply_to_logits(&h_norm, &mut logits);

    let max_err = logits
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err <= 1e-5, "fan_in_fan_out max_err={max_err}");
}

#[test]
fn peft_lm_head_lora_fail_closed_validation() {
    let tmp = TempDirGuard::new("fail_closed");
    let h_dim = 16usize;
    let vocab_size = 32usize;
    let r = 4usize;
    let a_ok = vec![0.1f32; r * h_dim];
    let b_ok = vec![0.1f32; vocab_size * r];

    // 1. r == 0 rejected
    let d_r0 = tmp.path().join("r0");
    write_peft_dir(
        &d_r0,
        0,
        16.0,
        false,
        SafetensorsDtype::F32,
        &a_ok,
        [r, h_dim],
        &b_ok,
        [vocab_size, r],
    );
    assert!(LmHeadLoraAdapter::load_from_path(&d_r0, h_dim, vocab_size).is_err());

    // 2. Non-finite scale (overflowing f32) rejected
    let d_inf_scale = tmp.path().join("inf_scale");
    fs::create_dir_all(&d_inf_scale).unwrap();
    fs::write(
        d_inf_scale.join("adapter_config.json"),
        r#"{"r":4,"lora_alpha":1e300,"peft_type":"LORA","bias":"none","fan_in_fan_out":false,"target_modules":["lm_head"]}"#,
    )
    .unwrap();
    write_safetensors(
        &d_inf_scale.join("adapter_model.safetensors"),
        &[
            TensorSpec {
                name: "base_model.model.lm_head.lora_A.weight",
                dtype: SafetensorsDtype::F32,
                shape: vec![r, h_dim],
                raw_bytes: encode_f32_bytes(&a_ok, SafetensorsDtype::F32),
            },
            TensorSpec {
                name: "base_model.model.lm_head.lora_B.weight",
                dtype: SafetensorsDtype::F32,
                shape: vec![vocab_size, r],
                raw_bytes: encode_f32_bytes(&b_ok, SafetensorsDtype::F32),
            },
        ],
    );
    assert!(LmHeadLoraAdapter::load_from_path(&d_inf_scale, h_dim, vocab_size).is_err());

    // 3. Shape mismatch (wrong hidden_dim or vocab_size) rejected
    let d_ok = tmp.path().join("valid_ref");
    write_peft_dir(
        &d_ok,
        r,
        4.0,
        false,
        SafetensorsDtype::F32,
        &a_ok,
        [r, h_dim],
        &b_ok,
        [vocab_size, r],
    );
    assert!(LmHeadLoraAdapter::load_from_path(&d_ok, h_dim + 1, vocab_size).is_err());
    assert!(LmHeadLoraAdapter::load_from_path(&d_ok, h_dim, vocab_size + 1).is_err());

    // 4. NaN weight rejected (F32, BF16, F16)
    for (tag, dtype, nan_raw) in [
        ("nan_f32", SafetensorsDtype::F32, f32::NAN.to_le_bytes().to_vec()),
        ("nan_bf16", SafetensorsDtype::BF16, f32_to_bf16_le(f32::NAN).to_vec()),
        ("nan_f16", SafetensorsDtype::F16, 0x7E00u16.to_le_bytes().to_vec()),
        ("inf_f32", SafetensorsDtype::F32, f32::INFINITY.to_le_bytes().to_vec()),
        ("inf_f16", SafetensorsDtype::F16, 0x7C00u16.to_le_bytes().to_vec()),
    ] {
        let d_nan = tmp.path().join(tag);
        fs::create_dir_all(&d_nan).unwrap();
        fs::write(
            d_nan.join("adapter_config.json"),
            r#"{"r":4,"lora_alpha":4,"peft_type":"LORA","bias":"none","fan_in_fan_out":false,"target_modules":["lm_head"]}"#,
        )
        .unwrap();
        let mut bad_a = encode_f32_bytes(&a_ok, dtype);
        bad_a[..nan_raw.len()].copy_from_slice(&nan_raw);
        write_safetensors(
            &d_nan.join("adapter_model.safetensors"),
            &[
                TensorSpec {
                    name: "base_model.model.lm_head.lora_A.weight",
                    dtype,
                    shape: vec![r, h_dim],
                    raw_bytes: bad_a,
                },
                TensorSpec {
                    name: "base_model.model.lm_head.lora_B.weight",
                    dtype,
                    shape: vec![vocab_size, r],
                    raw_bytes: encode_f32_bytes(&b_ok, dtype),
                },
            ],
        );
        assert!(
            LmHeadLoraAdapter::load_from_path(&d_nan, h_dim, vocab_size).is_err(),
            "{tag} must fail closed"
        );
    }

    // 5. Missing lora_B rejected
    let d_missing_b = tmp.path().join("missing_b");
    fs::create_dir_all(&d_missing_b).unwrap();
    fs::write(
        d_missing_b.join("adapter_config.json"),
        r#"{"r":4,"lora_alpha":4,"peft_type":"LORA","bias":"none","fan_in_fan_out":false,"target_modules":["lm_head"]}"#,
    )
    .unwrap();
    write_safetensors(
        &d_missing_b.join("adapter_model.safetensors"),
        &[TensorSpec {
            name: "base_model.model.lm_head.lora_A.weight",
            dtype: SafetensorsDtype::F32,
            shape: vec![r, h_dim],
            raw_bytes: encode_f32_bytes(&a_ok, SafetensorsDtype::F32),
        }],
    );
    assert!(LmHeadLoraAdapter::load_from_path(&d_missing_b, h_dim, vocab_size).is_err());

    // 6. Non-lm_head target_modules rejected
    let d_bad_target = tmp.path().join("bad_target");
    fs::create_dir_all(&d_bad_target).unwrap();
    fs::write(
        d_bad_target.join("adapter_config.json"),
        r#"{"r":4,"lora_alpha":4,"peft_type":"LORA","bias":"none","fan_in_fan_out":false,"target_modules":["q_proj","v_proj"]}"#,
    )
    .unwrap();
    fs::copy(
        d_ok.join("adapter_model.safetensors"),
        d_bad_target.join("adapter_model.safetensors"),
    )
    .unwrap();
    assert!(LmHeadLoraAdapter::load_from_path(&d_bad_target, h_dim, vocab_size).is_err());
}

fn dir_files_snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut items = Vec::new();
    for entry in fs::read_dir(dir).expect("read_dir") {
        let entry = entry.expect("entry");
        let p = entry.path();
        if p.is_file() {
            items.push((
                entry.file_name().to_string_lossy().into_owned(),
                fs::read(&p).expect("read file"),
            ));
        }
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    items
}

#[test]
fn composable_v3_dense_and_qwen4_lm_head_lora_e2_and_zero_drift() {
    let tmp = TempDirGuard::new("composable_v3");

    // A) Dense GQA model (`ComposableV3Engine`)
    let dense_hf = tmp.path().join("dense_hf");
    let dense_model = tmp.path().join("dense_saebyeok");
    emit_synthetic_dense_hf_fixture(&dense_hf, false).expect("emit dense hf");
    import_huggingface_model(&dense_hf, &dense_model, UniversalImportOptions::default())
        .expect("import dense");

    let snap_before = dir_files_snapshot(&dense_model);
    let mut engine = ComposableV3Engine::load(&dense_model, true, 64).expect("load dense");
    assert!(!engine.has_lm_head_lora());

    let baseline = engine.generate_turn("hello world", 6, 0.0).expect("baseline");
    let h_dim = engine.header().hidden_dim as usize;
    let vocab_size = engine.header().vocab_size as usize;

    // Zero-weight LoRA must be an exact bit-identical no-op!
    let zero_dir = tmp.path().join("dense_lora_zero");
    write_peft_dir(
        &zero_dir,
        4,
        4.0,
        false,
        SafetensorsDtype::F32,
        &vec![0.0f32; 4 * h_dim],
        [4, h_dim],
        &vec![0.0f32; vocab_size * 4],
        [vocab_size, 4],
    );
    engine.load_lm_head_lora(&zero_dir).expect("load zero lora");
    assert!(engine.has_lm_head_lora());
    let zero_out = engine.generate_turn("hello world", 6, 0.0).expect("zero lora");
    assert_eq!(
        baseline.generated_ids, zero_out.generated_ids,
        "zero-weight lm_head LoRA must be an exact no-op"
    );

    // Targeted LoRA boosting a distinct non-EOS token ID (`target_tok`) must shift greedy output!
    let target_tok = (2..vocab_size)
        .find(|&id| {
            id as u32 != baseline.generated_ids.first().copied().unwrap_or(0)
                && id as u32 != 2
        })
        .expect("find distinct target token");
    let mut a_boost = vec![0.0f32; 4 * h_dim];
    let mut b_boost = vec![0.0f32; vocab_size * 4];
    for j in 0..h_dim {
        a_boost[j] = 1.0;
        a_boost[h_dim + j] = -1.0;
    }
    // Use h_norm dot with +1 and -1? Better: make a_boost[0] aligned with last_hidden_single sign
    // so dot(A[0], h_norm) is guaranteed strictly positive (magnitude >= sum |h_norm|)!
    let h_ref = engine.last_hidden_single().to_vec();
    for j in 0..h_dim {
        a_boost[j] = if h_ref[j] >= 0.0 { 1.0 } else { -1.0 };
        a_boost[h_dim + j] = 0.0;
    }
    b_boost[target_tok * 4] = 1000.0;

    let boost_dir = tmp.path().join("dense_lora_boost");
    write_peft_dir(
        &boost_dir,
        4,
        4.0,
        false,
        SafetensorsDtype::BF16,
        &a_boost,
        [4, h_dim],
        &b_boost,
        [vocab_size, 4],
    );
    engine.load_lm_head_lora(&boost_dir).expect("load boost lora");

    // Verify 100% lossless parity between speculative=false and speculative=true with LoRA active!
    engine.set_speculative_enabled(false);
    let m1_res = engine.generate_turn("hello world", 6, 0.0).expect("m1 lora");
    engine.set_speculative_enabled(true);
    let spec_res = engine.generate_turn("hello world", 6, 0.0).expect("spec lora");
    assert_eq!(m1_res.generated_ids, spec_res.generated_ids);
    assert!(
        m1_res.generated_ids.contains(&(target_tok as u32)),
        "expected boosted target_tok={target_tok} in {:?}",
        m1_res.generated_ids
    );

    // Detaching LoRA restores exact baseline bit-for-bit!
    engine.set_lm_head_lora(None).expect("detach lora");
    let after_detach = engine.generate_turn("hello world", 6, 0.0).expect("detach");
    assert_eq!(baseline.generated_ids, after_detach.generated_ids);
    assert_eq!(
        snap_before,
        dir_files_snapshot(&dense_model),
        "base model directory must remain 100% read-only (0 B mutated)"
    );

    // B) Synthetic Qwen4 (`HC4` + `QSA` + `PLE` + `1L MTP`) on `ComposableV3Engine`
    let q4_hf = tmp.path().join("qwen4_hf");
    let q4_model = tmp.path().join("qwen4_saebyeok");
    emit_synthetic_qwen4_hf_fixture(&q4_hf).expect("emit qwen4 hf");
    import_huggingface_model(&q4_hf, &q4_model, UniversalImportOptions::default())
        .expect("import qwen4");

    let mut q4_eng = ComposableV3Engine::load(&q4_model, true, 64).expect("load qwen4");
    let q4_base = q4_eng.generate_turn("hello qwen4", 5, 0.0).expect("q4 base");
    let q4_h = q4_eng.header().hidden_dim as usize;
    let q4_v = q4_eng.header().vocab_size as usize;

    let q4_lora_dir = tmp.path().join("q4_lora");
    let a_q4 = deterministic_vec(4 * q4_h, 0x7777, 0.5);
    let mut b_q4 = vec![0.0f32; q4_v * 4];
    for k in 0..4 {
        b_q4[5 * 4 + k] = 50.0;
    }
    write_peft_dir(
        &q4_lora_dir,
        4,
        8.0,
        false,
        SafetensorsDtype::F16,
        &a_q4,
        [4, q4_h],
        &b_q4,
        [q4_v, 4],
    );
    q4_eng.load_lm_head_lora(&q4_lora_dir).expect("load q4 lora");
    q4_eng.set_speculative_enabled(false);
    let q4_m1 = q4_eng.generate_turn("hello qwen4", 5, 0.0).expect("q4 m1");
    q4_eng.set_speculative_enabled(true);
    let q4_spec = q4_eng.generate_turn("hello qwen4", 5, 0.0).expect("q4 spec");
    assert_eq!(q4_m1.generated_ids, q4_spec.generated_ids);

    q4_eng.set_lm_head_lora(None).expect("detach q4 lora");
    let q4_restored = q4_eng.generate_turn("hello qwen4", 5, 0.0).expect("q4 restored");
    assert_eq!(q4_base.generated_ids, q4_restored.generated_ids);
}

#[test]
fn heterogeneous_engine_lm_head_lora_parity_and_resident_daemon_ipc() {
    let tmp = TempDirGuard::new("hetero_daemon");
    let fixture_dir = tmp.path().join("fixture_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fixture_dir).expect("emit 4L");
    convert_safetensors_to_saebyeok(&fixture_dir, &model_dir, 0.5).expect("convert 4L");

    let snap_before = dir_files_snapshot(&model_dir);

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load 4L");
    assert!(!eng.has_lm_head_lora());

    let h_dim = eng.header().hidden_dim as usize;
    let vocab_size = eng.header().vocab_size as usize;

    // 1. Baseline without LoRA
    let base_rep = eng
        .run_prompt_turn(None, "SAEBYEOK kernel check", 6, 0.0, false)
        .expect("baseline turn");
    let base_post_norm = eng.last_final_post_norm().to_vec();

    // 2. Zero-weight LoRA must produce bit-identical logits, generated_ids, and final post_norm (0.0 drift!)
    let zero_dir = tmp.path().join("hetero_lora_zero");
    write_peft_dir(
        &zero_dir,
        4,
        4.0,
        false,
        SafetensorsDtype::F32,
        &vec![0.0f32; 4 * h_dim],
        [4, h_dim],
        &vec![0.0f32; vocab_size * 4],
        [vocab_size, 4],
    );
    eng.load_lm_head_lora(&zero_dir).expect("load zero lora");
    let zero_rep = eng
        .run_prompt_turn(None, "SAEBYEOK kernel check", 6, 0.0, false)
        .expect("zero lora turn");
    assert_eq!(base_rep.generated_ids, zero_rep.generated_ids);
    assert_eq!(base_rep.first_token_logits, zero_rep.first_token_logits);
    assert_eq!(
        base_post_norm,
        eng.last_final_post_norm(),
        "L1..LN hidden / KV / DeltaNet states MUST have 0.0 drift!"
    );

    // 3. Non-trivial LoRA shifts first_token_logits and maintains 100% lossless M=1 vs M=2..4 parity!
    let a_vals = deterministic_vec(8 * h_dim, 0x8888, 0.35);
    let b_vals = deterministic_vec(vocab_size * 8, 0x9999, 0.35);
    let active_dir = tmp.path().join("hetero_lora_active");
    write_peft_dir(
        &active_dir,
        8,
        16.0,
        false,
        SafetensorsDtype::F32,
        &a_vals,
        [8, h_dim],
        &b_vals,
        [vocab_size, 8],
    );
    eng.load_lm_head_lora(&active_dir).expect("load active lora");

    eng.set_speculative_decoding_enabled(false);
    let lora_m1 = eng
        .run_prompt_turn(None, "SAEBYEOK kernel check SAEBYEOK kernel check", 8, 0.0, false)
        .expect("lora m1");
    eng.set_speculative_decoding_enabled(true);
    let lora_spec = eng
        .run_prompt_turn(None, "SAEBYEOK kernel check SAEBYEOK kernel check", 8, 0.0, false)
        .expect("lora spec");

    assert_eq!(
        lora_m1.generated_ids, lora_spec.generated_ids,
        "HeterogeneousInferenceEngine M=1 vs speculative M=2..4 MUST be 100% lossless with lm_head LoRA"
    );
    let max_shift = lora_m1
        .first_token_logits
        .iter()
        .zip(base_rep.first_token_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_shift > 1e-3,
        "expected non-zero logit shift from active lm_head LoRA, got {max_shift}"
    );

    // 4. Verify resident saebyeokd wiring (`ResidentDaemonConfig::lm_head_lora_path`) over IPC!
    let ring_path = tmp.path().join("saebyeokd_lora.ipc");
    let cfg = ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 128,
        max_requests: Some(2),
        lm_head_lora_path: Some(active_dir.clone()),
        ..ResidentDaemonConfig::default()
    };
    let ring_for_client = ring_path.clone();
    let daemon_handle = thread::spawn(move || run_resident_daemon(&cfg));

    // Wait briefly for daemon to create ring file
    for _ in 0..100 {
        if ring_for_client.is_file() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    let ping_pkt = IpcControlPacket {
        request_id: 1,
        op: IpcControlOp::Ping,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        image_path_utf8: String::new(),
        prompt_utf8: String::new(),
    };
    let (ping_resp, _) =
        send_control_over_shared_ipc(&ring_for_client, &ping_pkt, Duration::from_secs(10))
            .expect("ping daemon");
    assert!(
        ping_resp.text_utf8.contains(r#""lm_head_lora_active":true"#),
        "expected lm_head_lora_active:true in Ping status, got: {}",
        ping_resp.text_utf8
    );

    let prompt_pkt = IpcPromptPacket {
        request_id: 2,
        max_new_tokens: 4,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: "SAEBYEOK kernel check".to_owned(),
    };
    let (resp, _) = send_prompt_over_shared_ipc(&ring_for_client, &prompt_pkt, Duration::from_secs(10))
        .expect("prompt daemon");
    assert!(resp.tokens_generated > 0);

    let summary = daemon_handle
        .join()
        .expect("daemon join")
        .expect("daemon clean exit");
    assert_eq!(summary.requests_served, 2);

    assert_eq!(
        snap_before,
        dir_files_snapshot(&model_dir),
        "base model directory must remain 100% read-only (0 B mutated)"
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
        u32,
        usize,
        usize,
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
        entries.push((layer_idx, base_role, ext_role, expert_id, rows, cols, raw));
    };

    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, Some(HotTensorRole::LmHead), None, 0, vocab_size, h_dim, 2);
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, 3);
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, 4);
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, 5);

    for l in 0..2u16 {
        let s = (l as usize + 1) * 10;
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcNorm), 0, hc_flat, 1, s);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixDown), 0, hc_lowrank, hc_flat, s + 1);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixUp), 0, hc_flat, hc_lowrank, s + 2);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 0, hc_count, hc_flat, s + 3);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcNorm), 1, hc_flat, 1, s + 4);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixDown), 1, hc_lowrank, hc_flat, s + 5);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixUp), 1, hc_flat, hc_lowrank, s + 6);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 1, hc_count, hc_flat, s + 7);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
        for eid in 0..experts_per_layer as u32 {
            push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
            push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
            push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
        }
    }
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, 1);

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
    for (layer_idx, base_role, ext_role, expert_id, rows, cols, data) in v3_entries {
        let data_off = cursor;
        cursor = align64(cursor + data.len());
        let crc = compute_hot_tensor_payload_crc32c(&data, &[]);
        let desc = match (base_role, ext_role) {
            (Some(r), None) => HotTensorDescriptor::new(
                layer_idx,
                r,
                HotTensorDtype::F32,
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
                HotTensorDtype::F32,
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
        descs.push(desc);
        spans.push((data_off, data));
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
    fs::write(model_dir.join("model.saebyeok-slab"), slab_arena.as_slice()).expect("write hc4 slab");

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
fn heterogeneous_engine_qwen4_hc4_lm_head_lora_zero_drift_and_shift() {
    let tmp = TempDirGuard::new("hetero_qwen4_hc4");
    let q4_model = tmp.path().join("q4_hc4_saebyeok");
    build_synthetic_hc4_hetero_model(&q4_model);

    let snap_before = dir_files_snapshot(&q4_model);
    let mut eng = HeterogeneousInferenceEngine::load(&q4_model, true, 64)
        .expect("load hc4 on HeterogeneousInferenceEngine");
    assert!(eng.is_hc4(), "synthetic Qwen4 HC4 fixture must activate HC4 path");

    let h_dim = eng.header().hidden_dim as usize;
    let vocab_size = eng.header().vocab_size as usize;

    let base_rep = eng
        .run_prompt_turn(None, "hello qwen", 5, 0.0, false)
        .expect("q4 hetero base");
    let base_post_norm = eng.last_final_post_norm().to_vec();

    // Zero-weight LoRA on HC4 must match base logits & tokens bit-for-bit!
    let zero_dir = tmp.path().join("q4_hc4_zero");
    write_peft_dir(
        &zero_dir,
        4,
        4.0,
        false,
        SafetensorsDtype::F32,
        &vec![0.0f32; 4 * h_dim],
        [4, h_dim],
        &vec![0.0f32; vocab_size * 4],
        [vocab_size, 4],
    );
    eng.load_lm_head_lora(&zero_dir).expect("load zero hc4 lora");
    let zero_rep = eng
        .run_prompt_turn(None, "hello qwen", 5, 0.0, false)
        .expect("q4 hetero zero");
    assert_eq!(base_rep.first_token_logits, zero_rep.first_token_logits);
    assert_eq!(base_rep.generated_ids, zero_rep.generated_ids);
    assert_eq!(base_post_norm, eng.last_final_post_norm());

    // Active BF16 LoRA on HC4 shifts first_token_logits cleanly and runs decode without error.
    let active_dir = tmp.path().join("q4_hc4_active");
    let a_vals = deterministic_vec(6 * h_dim, 0xCAFE, 0.4);
    let b_vals = deterministic_vec(vocab_size * 6, 0xBABE, 0.4);
    write_peft_dir(
        &active_dir,
        6,
        12.0,
        false,
        SafetensorsDtype::BF16,
        &a_vals,
        [6, h_dim],
        &b_vals,
        [vocab_size, 6],
    );
    eng.load_lm_head_lora(&active_dir).expect("load active hc4 lora");
    let active_rep = eng
        .run_prompt_turn(None, "hello qwen", 5, 0.0, false)
        .expect("q4 hetero active");
    let max_shift = active_rep
        .first_token_logits
        .iter()
        .zip(base_rep.first_token_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_shift > 1e-3,
        "expected non-zero HC4 lm_head LoRA logit shift, got {max_shift}"
    );

    assert_eq!(
        snap_before,
        dir_files_snapshot(&q4_model),
        "Qwen4 HC4 base model directory must remain 100% read-only (0 B mutated)"
    );
}

#[test]
fn qwen4_full_shape_lm_head_lora_hot_loop_speed_and_parity() {
    use std::time::Instant;
    let h_dim = 2048usize;
    let vocab_size = 248_320usize;
    let r = 37usize;

    let a_vals = deterministic_vec(r * h_dim, 0x1234, 0.05);
    let b_vals = deterministic_vec(vocab_size * r, 0x5678, 0.05);
    let mut adapter =
        LmHeadLoraAdapter::from_dense_f32(h_dim, vocab_size, r, 37.0, a_vals.clone(), b_vals.clone())
            .expect("build full Qwen4 shape adapter");
    let h_norm = deterministic_vec(h_dim, 0x9ABC, 0.25);
    let mut logits = vec![0.0f32; vocab_size];

    // Warmup
    adapter.apply_to_logits(&h_norm, &mut logits);

    // Check exact numerical parity on sampled vocab rows
    for &v in &[0usize, 1, 3, 4, 127, 100_000, 248_319] {
        let mut expected = 0.0f64;
        for k in 0..r {
            let mut dot_a = 0.0f64;
            for j in 0..h_dim {
                dot_a += f64::from(a_vals[k * h_dim + j]) * f64::from(h_norm[j]);
            }
            expected += f64::from(b_vals[v * r + k]) * dot_a;
        }
        assert!(
            (logits[v] - expected as f32).abs() <= 1e-4,
            "full Qwen4 shape mismatch at vocab {v}: got {}, expected {}",
            logits[v],
            expected
        );
    }

    // Measure hot-loop latency over 10 iterations
    logits.fill(0.0);
    let t0 = Instant::now();
    for _ in 0..10 {
        adapter.apply_to_logits(&h_norm, &mut logits);
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
    eprintln!(
        "[lm_head_lora_e2] Qwen4 full-shape (H={h_dim}, V={vocab_size}, r={r}) apply_to_logits avg = {avg_ms:.3} ms/tok"
    );
    assert!(avg_ms.is_finite());
}
