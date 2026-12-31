// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Universal Orthogonal PEFT `lm_head` LoRA Adapter (`0` `unsafe`, `0` external crates,
//! `0 B` hot-loop heap allocation during [`LmHeadLoraAdapter::apply_to_logits`]).
//!
//! Applies strictly after final `RMSNorm` / `HC4` collapse onto `lm_head` output logits:
//! ```text
//! logits += (lora_alpha / r) * (B @ (A @ h_norm))
//! ```
//! preserving `100%` read-only base model weights (`0 B` mutated) and `0.0` drift on all
//! `L1..L_N` KV / `Gated DeltaNet` caches. Compatible with HuggingFace PEFT `lm_head` LoRA
//! checkpoints (`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` and any `F32`/`BF16`/`F16` PEFT
//! `lm_head` adapter).

use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use saebyeok_core::{
    decode_tensor_bytes_to_f32, parse_json_strict_unique, parse_safetensors_header_bytes,
    parse_safetensors_header_prefix, JsonValue, SafetensorsDtype, SafetensorsTensorMeta,
};

/// Default environment variable fallback for `--lm-head-lora <PATH>` on `saebyeokd` startup.
pub const DEFAULT_LM_HEAD_LORA_ENV: &str = "SAEBYEOK_LM_HEAD_LORA";
/// Legacy environment variable fallback for backward compatibility.
pub const LEGACY_LM_HEAD_LORA_ENV: &str = "DAEHAN_LM_HEAD_LORA";

const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";
const ADAPTER_MODEL_FILENAME: &str = "adapter_model.safetensors";
const STACK_RANK_FAST_MAX: usize = 64;
const PARALLEL_FMA_THRESHOLD: usize = 1_000_000;
const MAX_LORA_WORKERS: usize = 8;

/// Parsed & validated HuggingFace PEFT `adapter_config.json` metadata for an `lm_head` LoRA.
#[derive(Debug, Clone, PartialEq)]
pub struct LmHeadLoraConfig {
    pub rank: usize,
    pub lora_alpha: f32,
    pub scale: f32,
    pub fan_in_fan_out: bool,
    pub use_rslora: bool,
    pub target_modules: Vec<String>,
    pub peft_type: String,
    pub base_model_name_or_path: Option<String>,
}

struct LoraPoolShared {
    r_stride: usize,
    num_bg_workers: usize,
    shutdown: AtomicBool,
    worker_aborted: AtomicBool,
    done_count: AtomicUsize,
    wake_lock: Mutex<u64>,
    wake_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    z_shared: RwLock<Vec<f32>>,
    worker_ranges: Vec<(usize, usize)>,
    worker_b_shards: Vec<Vec<f32>>,
    worker_outputs: Vec<Mutex<Vec<f32>>>,
}

struct LoraWorkerExitGuard {
    shared: Arc<LoraPoolShared>,
}

impl Drop for LoraWorkerExitGuard {
    fn drop(&mut self) {
        if !self.shared.shutdown.load(Ordering::Acquire) {
            self.shared.worker_aborted.store(true, Ordering::Release);
            let _dg = self
                .shared
                .done_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.done_cv.notify_all();
        }
    }
}

struct LoraVocabPool {
    shared: Arc<LoraPoolShared>,
    dispatch_lock: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
}

impl fmt::Debug for LoraVocabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoraVocabPool")
            .field("num_bg_workers", &self.shared.num_bg_workers)
            .field("r_stride", &self.shared.r_stride)
            .finish()
    }
}

impl Drop for LoraVocabPool {
    fn drop(&mut self) {
        {
            let _g = self
                .shared
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.wake_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl LoraVocabPool {
    fn spawn(
        b_padded_full: &[f32],
        vocab_size: usize,
        r_stride: usize,
        total_threads: usize,
    ) -> Option<(Vec<f32>, usize, Self)> {
        let total_threads = total_threads.clamp(2, MAX_LORA_WORKERS).min(vocab_size);
        let num_bg = total_threads - 1;
        let rows_per_shard = vocab_size.div_ceil(total_threads);
        let main_end = rows_per_shard.min(vocab_size);
        let main_b_shard = b_padded_full[0..main_end * r_stride].to_vec();

        let mut worker_ranges = Vec::with_capacity(num_bg);
        let mut worker_outputs = Vec::with_capacity(num_bg);
        let mut worker_b_shards = Vec::with_capacity(num_bg);

        let mut start = main_end;
        for w in 0..num_bg {
            let end = if w + 1 == num_bg {
                vocab_size
            } else {
                start.saturating_add(rows_per_shard).min(vocab_size)
            };
            let count = end.saturating_sub(start);
            worker_ranges.push((start, end));
            worker_outputs.push(Mutex::new(vec![0.0f32; count]));
            worker_b_shards.push(b_padded_full[start * r_stride..end * r_stride].to_vec());
            start = end;
        }

        let shared = Arc::new(LoraPoolShared {
            r_stride,
            num_bg_workers: num_bg,
            shutdown: AtomicBool::new(false),
            worker_aborted: AtomicBool::new(false),
            done_count: AtomicUsize::new(0),
            wake_lock: Mutex::new(0),
            wake_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            z_shared: RwLock::new(vec![0.0f32; r_stride]),
            worker_ranges,
            worker_b_shards,
            worker_outputs,
        });

        let mut handles = Vec::with_capacity(num_bg);
        for worker_idx in 0..num_bg {
            let sh = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("saebyeok-lora-{worker_idx}"))
                .spawn(move || {
                    let _exit_guard = LoraWorkerExitGuard {
                        shared: Arc::clone(&sh),
                    };
                    let mut seen_epoch = 0u64;
                    let mut z_local = vec![0.0f32; sh.r_stride];
                    loop {
                        let target_epoch = {
                            let mut g = sh.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                            while *g == seen_epoch && !sh.shutdown.load(Ordering::Acquire) {
                                g = sh.wake_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            if sh.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            *g
                        };

                        {
                            let zr = sh.z_shared.read().unwrap_or_else(|e| e.into_inner());
                            z_local.copy_from_slice(&zr);
                        }

                        {
                            let mut out = sh.worker_outputs[worker_idx]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            write_b_rows_aligned(
                                &sh.worker_b_shards[worker_idx],
                                &z_local,
                                &mut out,
                            );
                        }

                        seen_epoch = target_epoch;
                        if sh.done_count.fetch_add(1, Ordering::AcqRel) + 1 == sh.num_bg_workers {
                            let _dg = sh.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                            sh.done_cv.notify_one();
                        }
                    }
                })
            {
                Ok(h) => handles.push(h),
                Err(_) => {
                    shared.shutdown.store(true, Ordering::Release);
                    {
                        let mut g = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
                        *g = g.wrapping_add(1);
                        shared.wake_cv.notify_all();
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return None;
                }
            }
        }

        Some((
            main_b_shard,
            main_end,
            Self {
                shared,
                dispatch_lock: Mutex::new(()),
                handles,
            },
        ))
    }

    fn execute(&self, main_b_shard: &[f32], main_end: usize, z_padded: &[f32], logits: &mut [f32]) {
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.shared.worker_aborted.load(Ordering::Acquire) {
            accum_b_rows_aligned(main_b_shard, z_padded, &mut logits[..main_end]);
            for (w, &(start, end)) in self.shared.worker_ranges.iter().enumerate() {
                accum_b_rows_aligned(
                    &self.shared.worker_b_shards[w],
                    z_padded,
                    &mut logits[start..end],
                );
            }
            return;
        }
        {
            let mut zw = self
                .shared
                .z_shared
                .write()
                .unwrap_or_else(|e| e.into_inner());
            zw.copy_from_slice(z_padded);
        }
        self.shared.done_count.store(0, Ordering::Release);
        {
            let mut g = self
                .shared
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *g = g.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }

        // Main thread computes shard 0 directly into `logits[0..main_end]` concurrently with workers.
        accum_b_rows_aligned(main_b_shard, z_padded, &mut logits[..main_end]);

        let target = self.shared.num_bg_workers;
        let mut spins = 0usize;
        while self.shared.done_count.load(Ordering::Acquire) < target
            && !self.shared.worker_aborted.load(Ordering::Acquire)
        {
            if spins < 4096 {
                core::hint::spin_loop();
                spins += 1;
            } else {
                let mut dg = self
                    .shared
                    .done_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                while self.shared.done_count.load(Ordering::Acquire) < target
                    && !self.shared.worker_aborted.load(Ordering::Acquire)
                {
                    dg = self
                        .shared
                        .done_cv
                        .wait(dg)
                        .unwrap_or_else(|e| e.into_inner());
                }
                break;
            }
        }

        if self.shared.worker_aborted.load(Ordering::Acquire) {
            for (w, &(start, end)) in self.shared.worker_ranges.iter().enumerate() {
                accum_b_rows_aligned(
                    &self.shared.worker_b_shards[w],
                    z_padded,
                    &mut logits[start..end],
                );
            }
            return;
        }

        for (w, &(start, end)) in self.shared.worker_ranges.iter().enumerate() {
            let out = self.shared.worker_outputs[w]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let dst = &mut logits[start..end];
            for (d, &delta) in dst.iter_mut().zip(out.iter()) {
                *d += delta;
            }
        }
    }
}

/// Pre-decoded, zero-allocation hot-loop PEFT `lm_head` LoRA adapter.
///
/// Stores `A` row-major `[rank, hidden_dim]` and `B` row-major `[vocab_size, r_stride]` (zero-padded
/// to a multiple of `8` for aligned SIMD dot products without remainder loops), with preallocated
/// scratch `z: Vec<f32>` (`len == r_stride`). For large vocabularies (`vocab_size * rank >= 1M`,
/// e.g. `Qwen4` `248320 x 37`), uses a persistent zero-alloc shard worker pool to achieve sub-ms
/// per-token latency while maintaining `#![forbid(unsafe_code)]`.
#[derive(Debug, Clone)]
pub struct LmHeadLoraAdapter {
    config: LmHeadLoraConfig,
    hidden_dim: usize,
    vocab_size: usize,
    rank: usize,
    r_stride: usize,
    scale: f32,
    source_dtype_a: SafetensorsDtype,
    source_dtype_b: SafetensorsDtype,
    a_row_major: Vec<f32>,
    b_main_shard: Vec<f32>,
    b_gpu_bytes: Vec<u8>,
    b_gpu_is_bf16: bool,
    main_vocab_end: usize,
    z: Vec<f32>,
    pool: Option<Arc<LoraVocabPool>>,
}

struct ParsedPeftConfig {
    rank: usize,
    lora_alpha: f32,
    scale: f32,
    fan_in_fan_out: bool,
    use_rslora: bool,
    target_modules: Vec<String>,
    peft_type: String,
    base_model_name_or_path: Option<String>,
}

fn parse_peft_adapter_config_json(json_str: &str) -> Result<ParsedPeftConfig, String> {
    let root = parse_json_strict_unique(json_str)
        .map_err(|e| format!("failed to parse PEFT adapter_config.json: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "PEFT adapter_config.json root must be a JSON object".to_owned())?;

    let peft_type = match obj.get("peft_type") {
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| "PEFT adapter_config.json 'peft_type' must be a string".to_owned())?;
            if !s.eq_ignore_ascii_case("LORA") {
                return Err(format!(
                    "unsupported PEFT adapter type '{s}' (only 'LORA' is supported)"
                ));
            }
            s.to_owned()
        }
        None => "LORA".to_owned(),
    };

    if let Some(bias_val) = obj.get("bias") {
        let bias = bias_val
            .as_str()
            .ok_or_else(|| "PEFT adapter_config.json 'bias' must be a string".to_owned())?;
        if !bias.eq_ignore_ascii_case("none") {
            return Err(format!(
                "unsupported PEFT LoRA bias mode '{bias}' (only 'none' is supported)"
            ));
        }
    }

    let rank_u64 = match obj.get("r") {
        Some(JsonValue::Int(i)) if *i > 0 => *i as u64,
        Some(JsonValue::Int(i)) => {
            return Err(format!("PEFT LoRA rank 'r' must be >= 1 (got {i})"));
        }
        Some(_) => {
            return Err("PEFT adapter_config.json 'r' must be a positive integer".to_owned());
        }
        None => {
            return Err("PEFT adapter_config.json missing required field 'r'".to_owned());
        }
    };
    let rank = usize::try_from(rank_u64)
        .map_err(|_| format!("PEFT LoRA rank 'r' ({rank_u64}) exceeds usize"))?;

    let lora_alpha_f64 = obj
        .get("lora_alpha")
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| {
            "PEFT adapter_config.json missing or non-numeric required field 'lora_alpha'".to_owned()
        })?;
    if !lora_alpha_f64.is_finite() {
        return Err(format!(
            "PEFT adapter_config.json 'lora_alpha' must be finite (got {lora_alpha_f64})"
        ));
    }

    let fan_in_fan_out = match obj.get("fan_in_fan_out") {
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => {
            return Err("PEFT adapter_config.json 'fan_in_fan_out' must be a boolean".to_owned());
        }
        None => false,
    };

    let use_rslora = match obj.get("use_rslora") {
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => {
            return Err("PEFT adapter_config.json 'use_rslora' must be a boolean".to_owned());
        }
        None => false,
    };

    let denom = if use_rslora {
        (rank as f64).sqrt()
    } else {
        rank as f64
    };
    let scale_f64 = lora_alpha_f64 / denom;
    let lora_alpha = lora_alpha_f64 as f32;
    let scale = scale_f64 as f32;
    if !lora_alpha.is_finite() || !scale.is_finite() {
        return Err(format!(
            "non-finite LoRA scale computed from lora_alpha={lora_alpha_f64}, r={rank}"
        ));
    }

    let target_modules = match obj.get("target_modules") {
        Some(JsonValue::Array(arr)) => {
            let mut mods = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    "PEFT adapter_config.json 'target_modules' entries must be strings".to_owned()
                })?;
                mods.push(s.to_owned());
            }
            if !mods.iter().any(|m| m == "lm_head") {
                return Err(format!(
                    "PEFT adapter_config.json 'target_modules' {mods:?} does not include 'lm_head'"
                ));
            }
            mods
        }
        Some(JsonValue::String(s)) => {
            if s != "lm_head" {
                return Err(format!(
                    "PEFT adapter_config.json 'target_modules' ('{s}') does not target 'lm_head'"
                ));
            }
            vec![s.clone()]
        }
        Some(_) => {
            return Err(
                "PEFT adapter_config.json 'target_modules' must be a string or string array"
                    .to_owned(),
            );
        }
        None => vec!["lm_head".to_owned()],
    };

    let base_model_name_or_path = match obj.get("base_model_name_or_path") {
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(JsonValue::Null) | None => None,
        Some(_) => {
            return Err(
                "PEFT adapter_config.json 'base_model_name_or_path' must be a string or null"
                    .to_owned(),
            );
        }
    };

    Ok(ParsedPeftConfig {
        rank,
        lora_alpha,
        scale,
        fan_in_fan_out,
        use_rslora,
        target_modules,
        peft_type,
        base_model_name_or_path,
    })
}

fn is_lm_head_lora_a_name(name: &str) -> bool {
    name.contains("lm_head") && name.contains("lora_A") && name.ends_with(".weight")
}

fn is_lm_head_lora_b_name(name: &str) -> bool {
    name.contains("lm_head") && name.contains("lora_B") && name.ends_with(".weight")
}

fn resolve_adapter_paths(path: &Path) -> Result<(PathBuf, Option<PathBuf>), String> {
    if path.is_dir() {
        let weights = path.join(ADAPTER_MODEL_FILENAME);
        let config = path.join(ADAPTER_CONFIG_FILENAME);
        if !config.is_file() {
            return Err(format!(
                "PEFT adapter directory '{}' is missing '{}'",
                path.display(),
                ADAPTER_CONFIG_FILENAME
            ));
        }
        if !weights.is_file() {
            return Err(format!(
                "PEFT adapter directory '{}' is missing '{}'",
                path.display(),
                ADAPTER_MODEL_FILENAME
            ));
        }
        Ok((weights, Some(config)))
    } else if path.is_file() {
        let sibling_cfg = path
            .parent()
            .map(|p| p.join(ADAPTER_CONFIG_FILENAME))
            .filter(|p| p.is_file());
        Ok((path.to_path_buf(), sibling_cfg))
    } else {
        Err(format!(
            "lm_head LoRA path '{}' does not exist",
            path.display()
        ))
    }
}

fn read_and_decode_tensor(
    file: &mut File,
    data_start_offset: u64,
    meta: &SafetensorsTensorMeta,
) -> Result<Vec<f32>, String> {
    let numel_u64 = meta
        .numel()
        .ok_or_else(|| format!("tensor '{}' shape overflow", meta.name))?;
    let numel = usize::try_from(numel_u64)
        .map_err(|_| format!("tensor '{}' numel ({numel_u64}) exceeds usize", meta.name))?;
    let byte_len = usize::try_from(meta.byte_len())
        .map_err(|_| format!("tensor '{}' byte length exceeds usize", meta.name))?;

    let seek_pos = data_start_offset
        .checked_add(meta.data_offsets.0)
        .ok_or_else(|| format!("tensor '{}' file offset overflow", meta.name))?;
    file.seek(SeekFrom::Start(seek_pos))
        .map_err(|e| format!("failed to seek to tensor '{}': {e}", meta.name))?;
    let mut raw = vec![0u8; byte_len];
    file.read_exact(&mut raw)
        .map_err(|e| format!("failed to read tensor '{}': {e}", meta.name))?;

    let mut out = vec![0.0f32; numel];
    decode_tensor_bytes_to_f32(meta.dtype, &raw, &mut out)
        .map_err(|e| format!("failed to decode tensor '{}' ({:?}): {e}", meta.name, meta.dtype))?;

    for (idx, &v) in out.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!(
                "non-finite (NaN/Inf) weight detected in tensor '{}' at flat index {idx}",
                meta.name
            ));
        }
    }
    Ok(out)
}

fn transpose_2d_f32(src: &[f32], src_rows: usize, src_cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src_rows * src_cols];
    for r in 0..src_rows {
        let src_row = &src[r * src_cols..(r + 1) * src_cols];
        for c in 0..src_cols {
            dst[c * src_rows + r] = src_row[c];
        }
    }
    dst
}

fn pad_b_rows_to_stride8(b_row_major: Vec<f32>, vocab_size: usize, rank: usize) -> (Vec<f32>, usize) {
    let r_stride = rank.div_ceil(8) * 8;
    if r_stride == rank {
        return (b_row_major, r_stride);
    }
    let mut padded = vec![0.0f32; vocab_size * r_stride];
    for v in 0..vocab_size {
        padded[v * r_stride..v * r_stride + rank]
            .copy_from_slice(&b_row_major[v * rank..(v + 1) * rank]);
    }
    (padded, r_stride)
}

#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    let mut a_it = a.chunks_exact(8);
    let mut b_it = b.chunks_exact(8);
    for (ac, bc) in (&mut a_it).zip(&mut b_it) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }
    let mut rem_sum = ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7));
    for (&x, &y) in a_it.remainder().iter().zip(b_it.remainder().iter()) {
        rem_sum += x * y;
    }
    rem_sum
}

#[inline]
fn dot_f32_aligned8(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    for (ac, bc) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }
    ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7))
}

#[inline]
fn accum_b_rows_aligned(b_padded: &[f32], z_padded: &[f32], logits: &mut [f32]) {
    let r = z_padded.len();
    if r <= STACK_RANK_FAST_MAX {
        let mut z_stack = [0.0f32; STACK_RANK_FAST_MAX];
        z_stack[..r].copy_from_slice(z_padded);
        let zs = &z_stack[..r];
        let row4 = r * 4;
        let mut b_chunks = b_padded.chunks_exact(row4);
        let mut l_chunks = logits.chunks_exact_mut(4);
        for (b4, l4) in (&mut b_chunks).zip(&mut l_chunks) {
            l4[0] += dot_f32_aligned8(&b4[0..r], zs);
            l4[1] += dot_f32_aligned8(&b4[r..2 * r], zs);
            l4[2] += dot_f32_aligned8(&b4[2 * r..3 * r], zs);
            l4[3] += dot_f32_aligned8(&b4[3 * r..row4], zs);
        }
        for (b_row, dst) in b_chunks
            .remainder()
            .chunks_exact(r)
            .zip(l_chunks.into_remainder().iter_mut())
        {
            *dst += dot_f32_aligned8(b_row, zs);
        }
    } else {
        let row4 = r * 4;
        let mut b_chunks = b_padded.chunks_exact(row4);
        let mut l_chunks = logits.chunks_exact_mut(4);
        for (b4, l4) in (&mut b_chunks).zip(&mut l_chunks) {
            l4[0] += dot_f32_aligned8(&b4[0..r], z_padded);
            l4[1] += dot_f32_aligned8(&b4[r..2 * r], z_padded);
            l4[2] += dot_f32_aligned8(&b4[2 * r..3 * r], z_padded);
            l4[3] += dot_f32_aligned8(&b4[3 * r..row4], z_padded);
        }
        for (b_row, dst) in b_chunks
            .remainder()
            .chunks_exact(r)
            .zip(l_chunks.into_remainder().iter_mut())
        {
            *dst += dot_f32_aligned8(b_row, z_padded);
        }
    }
}

#[inline]
fn write_b_rows_aligned(b_padded: &[f32], z_padded: &[f32], out: &mut [f32]) {
    let r = z_padded.len();
    if r <= STACK_RANK_FAST_MAX {
        let mut z_stack = [0.0f32; STACK_RANK_FAST_MAX];
        z_stack[..r].copy_from_slice(z_padded);
        let zs = &z_stack[..r];
        let row4 = r * 4;
        let mut b_chunks = b_padded.chunks_exact(row4);
        let mut l_chunks = out.chunks_exact_mut(4);
        for (b4, l4) in (&mut b_chunks).zip(&mut l_chunks) {
            l4[0] = dot_f32_aligned8(&b4[0..r], zs);
            l4[1] = dot_f32_aligned8(&b4[r..2 * r], zs);
            l4[2] = dot_f32_aligned8(&b4[2 * r..3 * r], zs);
            l4[3] = dot_f32_aligned8(&b4[3 * r..row4], zs);
        }
        for (b_row, dst) in b_chunks
            .remainder()
            .chunks_exact(r)
            .zip(l_chunks.into_remainder().iter_mut())
        {
            *dst = dot_f32_aligned8(b_row, zs);
        }
    } else {
        let row4 = r * 4;
        let mut b_chunks = b_padded.chunks_exact(row4);
        let mut l_chunks = out.chunks_exact_mut(4);
        for (b4, l4) in (&mut b_chunks).zip(&mut l_chunks) {
            l4[0] = dot_f32_aligned8(&b4[0..r], z_padded);
            l4[1] = dot_f32_aligned8(&b4[r..2 * r], z_padded);
            l4[2] = dot_f32_aligned8(&b4[2 * r..3 * r], z_padded);
            l4[3] = dot_f32_aligned8(&b4[3 * r..row4], z_padded);
        }
        for (b_row, dst) in b_chunks
            .remainder()
            .chunks_exact(r)
            .zip(l_chunks.into_remainder().iter_mut())
        {
            *dst = dot_f32_aligned8(b_row, z_padded);
        }
    }
}

impl LmHeadLoraAdapter {
    fn build_internal(
        config: LmHeadLoraConfig,
        hidden_dim: usize,
        vocab_size: usize,
        source_dtype_a: SafetensorsDtype,
        source_dtype_b: SafetensorsDtype,
        a_row_major: Vec<f32>,
        b_row_major: Vec<f32>,
    ) -> Self {
        let rank = config.rank;
        let scale = config.scale;
        let b_gpu_is_bf16 = source_dtype_b == SafetensorsDtype::BF16
            || vocab_size.saturating_mul(rank).saturating_mul(4) > 20 * 1024 * 1024;
        let b_gpu_bytes = if b_gpu_is_bf16 {
            let mut out = Vec::with_capacity(b_row_major.len() * 2);
            for &v in &b_row_major {
                let bits = v.to_bits();
                let lsb = (bits >> 16) & 1;
                let bf16 = (bits.wrapping_add(0x7FFF_u32.wrapping_add(lsb)) >> 16) as u16;
                out.extend_from_slice(&bf16.to_le_bytes());
            }
            out
        } else {
            let mut out = Vec::with_capacity(b_row_major.len() * 4);
            for &v in &b_row_major {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let (b_padded, r_stride) = pad_b_rows_to_stride8(b_row_major, vocab_size, rank);
        let avail_threads = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(MAX_LORA_WORKERS);
        let use_pool = vocab_size.saturating_mul(rank) >= PARALLEL_FMA_THRESHOLD
            && avail_threads >= 2
            && vocab_size >= avail_threads;
        let (b_main_shard, main_vocab_end, pool) = if use_pool {
            if let Some((main_b, main_end, p)) =
                LoraVocabPool::spawn(&b_padded, vocab_size, r_stride, avail_threads)
            {
                (main_b, main_end, Some(Arc::new(p)))
            } else {
                (b_padded, vocab_size, None)
            }
        } else {
            (b_padded, vocab_size, None)
        };
        Self {
            config,
            hidden_dim,
            vocab_size,
            rank,
            r_stride,
            scale,
            source_dtype_a,
            source_dtype_b,
            a_row_major,
            b_main_shard,
            b_gpu_bytes,
            b_gpu_is_bf16,
            main_vocab_end,
            z: vec![0.0f32; r_stride],
            pool,
        }
    }

    /// Load a PEFT `lm_head` LoRA adapter from either:
    /// - a PEFT directory containing `adapter_config.json` and `adapter_model.safetensors`, OR
    /// - a direct `.safetensors` file (reading sibling `adapter_config.json` if present, otherwise
    ///   defaulting `scale = 1.0` and `fan_in_fan_out = false`).
    ///
    /// Fails closed on `r == 0`, non-finite `scale`, missing/ambiguous `lora_A`/`lora_B`,
    /// unsupported dtype, shape mismatch against `(expected_hidden_dim, expected_vocab_size)`,
    /// or any `NaN`/`Inf` tensor weight.
    pub fn load_from_path(
        path: &Path,
        expected_hidden_dim: usize,
        expected_vocab_size: usize,
    ) -> Result<Self, String> {
        if expected_hidden_dim == 0 || expected_vocab_size == 0 {
            return Err(format!(
                "expected model dimensions must be non-zero (hidden_dim={expected_hidden_dim}, vocab_size={expected_vocab_size})"
            ));
        }

        let (weights_path, config_path_opt) = resolve_adapter_paths(path)?;
        let parsed_cfg = if let Some(cfg_path) = config_path_opt {
            let cfg_text = fs::read_to_string(&cfg_path)
                .map_err(|e| format!("failed to read '{}': {e}", cfg_path.display()))?;
            Some(parse_peft_adapter_config_json(&cfg_text)?)
        } else {
            None
        };

        let mut file = File::open(&weights_path)
            .map_err(|e| format!("failed to open '{}': {e}", weights_path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", weights_path.display()))?
            .len();
        if file_len < 8 {
            return Err(format!(
                "safetensors file '{}' is truncated ({file_len} B < 8 B prefix)",
                weights_path.display()
            ));
        }

        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|e| format!("failed to read safetensors prefix '{}': {e}", weights_path.display()))?;
        let header_len = parse_safetensors_header_prefix(&prefix)
            .map_err(|e| format!("invalid safetensors prefix '{}': {e}", weights_path.display()))?;
        let data_start_offset = 8u64
            .checked_add(header_len as u64)
            .ok_or_else(|| "safetensors header offset overflow".to_owned())?;
        if data_start_offset > file_len {
            return Err(format!(
                "safetensors header length ({header_len} B) exceeds file size ({file_len} B) in '{}'",
                weights_path.display()
            ));
        }

        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("failed to read safetensors header '{}': {e}", weights_path.display()))?;
        let data_section_len = file_len - data_start_offset;
        let manifest = parse_safetensors_header_bytes(&header_bytes, data_section_len)
            .map_err(|e| format!("invalid safetensors header '{}': {e}", weights_path.display()))?;

        let mut lora_a_matches: Vec<&SafetensorsTensorMeta> = Vec::new();
        let mut lora_b_matches: Vec<&SafetensorsTensorMeta> = Vec::new();
        for meta in manifest.tensors.values() {
            if is_lm_head_lora_a_name(&meta.name) {
                lora_a_matches.push(meta);
            } else if is_lm_head_lora_b_name(&meta.name) {
                lora_b_matches.push(meta);
            }
        }
        if lora_a_matches.is_empty() {
            return Err(format!(
                "missing '*lm_head*lora_A*.weight' tensor in '{}'",
                weights_path.display()
            ));
        }
        if lora_a_matches.len() > 1 {
            let names: Vec<&str> = lora_a_matches.iter().map(|m| m.name.as_str()).collect();
            return Err(format!(
                "ambiguous multiple lm_head lora_A tensors in '{}': {names:?}",
                weights_path.display()
            ));
        }
        if lora_b_matches.is_empty() {
            return Err(format!(
                "missing '*lm_head*lora_B*.weight' tensor in '{}'",
                weights_path.display()
            ));
        }
        if lora_b_matches.len() > 1 {
            let names: Vec<&str> = lora_b_matches.iter().map(|m| m.name.as_str()).collect();
            return Err(format!(
                "ambiguous multiple lm_head lora_B tensors in '{}': {names:?}",
                weights_path.display()
            ));
        }

        let meta_a = lora_a_matches[0];
        let meta_b = lora_b_matches[0];
        if meta_a.shape.len() != 2 {
            return Err(format!(
                "tensor '{}' must be 2D (got shape {:?})",
                meta_a.name, meta_a.shape
            ));
        }
        if meta_b.shape.len() != 2 {
            return Err(format!(
                "tensor '{}' must be 2D (got shape {:?})",
                meta_b.name, meta_b.shape
            ));
        }

        let fan_in_fan_out = parsed_cfg.as_ref().is_some_and(|c| c.fan_in_fan_out);
        let (inferred_r_a, inferred_h) = if fan_in_fan_out {
            (meta_a.shape[1], meta_a.shape[0])
        } else {
            (meta_a.shape[0], meta_a.shape[1])
        };
        let (inferred_v, inferred_r_b) = if fan_in_fan_out {
            (meta_b.shape[1], meta_b.shape[0])
        } else {
            (meta_b.shape[0], meta_b.shape[1])
        };

        if inferred_r_a == 0 || inferred_r_b == 0 {
            return Err(format!(
                "LoRA rank dimension must be >= 1 (lora_A={:?}, lora_B={:?})",
                meta_a.shape, meta_b.shape
            ));
        }
        if inferred_r_a != inferred_r_b {
            return Err(format!(
                "LoRA rank mismatch between '{}' ({:?}) and '{}' ({:?}) with fan_in_fan_out={fan_in_fan_out}",
                meta_a.name, meta_a.shape, meta_b.name, meta_b.shape
            ));
        }
        if inferred_h != expected_hidden_dim {
            return Err(format!(
                "LoRA '{}' hidden_dim mismatch: got {inferred_h} (shape {:?}, fan_in_fan_out={fan_in_fan_out}), expected {expected_hidden_dim}",
                meta_a.name, meta_a.shape
            ));
        }
        if inferred_v != expected_vocab_size {
            return Err(format!(
                "LoRA '{}' vocab_size mismatch: got {inferred_v} (shape {:?}, fan_in_fan_out={fan_in_fan_out}), expected {expected_vocab_size}",
                meta_b.name, meta_b.shape
            ));
        }

        let config = match parsed_cfg {
            Some(c) => {
                if c.rank != inferred_r_a {
                    return Err(format!(
                        "PEFT config rank r={} != tensor rank {} (lora_A={:?}, lora_B={:?})",
                        c.rank, inferred_r_a, meta_a.shape, meta_b.shape
                    ));
                }
                LmHeadLoraConfig {
                    rank: c.rank,
                    lora_alpha: c.lora_alpha,
                    scale: c.scale,
                    fan_in_fan_out: c.fan_in_fan_out,
                    use_rslora: c.use_rslora,
                    target_modules: c.target_modules,
                    peft_type: c.peft_type,
                    base_model_name_or_path: c.base_model_name_or_path,
                }
            }
            None => LmHeadLoraConfig {
                rank: inferred_r_a,
                lora_alpha: inferred_r_a as f32,
                scale: 1.0,
                fan_in_fan_out: false,
                use_rslora: false,
                target_modules: vec!["lm_head".to_owned()],
                peft_type: "LORA".to_owned(),
                base_model_name_or_path: None,
            },
        };

        let raw_a = read_and_decode_tensor(&mut file, data_start_offset, meta_a)?;
        let raw_b = read_and_decode_tensor(&mut file, data_start_offset, meta_b)?;

        let a_row_major = if fan_in_fan_out {
            transpose_2d_f32(&raw_a, expected_hidden_dim, config.rank)
        } else {
            raw_a
        };
        let b_row_major = if fan_in_fan_out {
            transpose_2d_f32(&raw_b, config.rank, expected_vocab_size)
        } else {
            raw_b
        };

        Ok(Self::build_internal(
            config,
            expected_hidden_dim,
            expected_vocab_size,
            meta_a.dtype,
            meta_b.dtype,
            a_row_major,
            b_row_major,
        ))
    }

    /// Construct an adapter directly from validated row-major `F32` matrices
    /// (`a_row_major: [rank * hidden_dim]`, `b_row_major: [vocab_size * rank]`).
    pub fn from_dense_f32(
        hidden_dim: usize,
        vocab_size: usize,
        rank: usize,
        lora_alpha: f32,
        a_row_major: Vec<f32>,
        b_row_major: Vec<f32>,
    ) -> Result<Self, String> {
        if hidden_dim == 0 || vocab_size == 0 || rank == 0 {
            return Err("hidden_dim, vocab_size, and rank must all be >= 1".to_owned());
        }
        let scale = lora_alpha / (rank as f32);
        if !lora_alpha.is_finite() || !scale.is_finite() {
            return Err(format!(
                "non-finite lora_alpha={lora_alpha} or scale={scale}"
            ));
        }
        let expected_a = rank
            .checked_mul(hidden_dim)
            .ok_or_else(|| "rank * hidden_dim overflow".to_owned())?;
        let expected_b = vocab_size
            .checked_mul(rank)
            .ok_or_else(|| "vocab_size * rank overflow".to_owned())?;
        if a_row_major.len() != expected_a {
            return Err(format!(
                "lora_A length {} != expected {expected_a}",
                a_row_major.len()
            ));
        }
        if b_row_major.len() != expected_b {
            return Err(format!(
                "lora_B length {} != expected {expected_b}",
                b_row_major.len()
            ));
        }
        if a_row_major.iter().any(|v| !v.is_finite()) {
            return Err("non-finite (NaN/Inf) weight in lora_A".to_owned());
        }
        if b_row_major.iter().any(|v| !v.is_finite()) {
            return Err("non-finite (NaN/Inf) weight in lora_B".to_owned());
        }
        let config = LmHeadLoraConfig {
            rank,
            lora_alpha,
            scale,
            fan_in_fan_out: false,
            use_rslora: false,
            target_modules: vec!["lm_head".to_owned()],
            peft_type: "LORA".to_owned(),
            base_model_name_or_path: None,
        };
        Ok(Self::build_internal(
            config,
            hidden_dim,
            vocab_size,
            SafetensorsDtype::F32,
            SafetensorsDtype::F32,
            a_row_major,
            b_row_major,
        ))
    }

    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.scale
    }

    #[must_use]
    pub const fn config(&self) -> &LmHeadLoraConfig {
        &self.config
    }

    #[must_use]
    pub const fn source_dtype_a(&self) -> SafetensorsDtype {
        self.source_dtype_a
    }

    #[must_use]
    pub const fn source_dtype_b(&self) -> SafetensorsDtype {
        self.source_dtype_b
    }

    /// Row-major `F32` `lora_A` matrix `[rank * hidden_dim]` for direct GPU PTX upload (`B0`).
    #[must_use]
    pub fn a_f32(&self) -> &[f32] {
        &self.a_row_major
    }

    /// Compact row-major `lora_B` payload (`BF16` `2 B/elem` or `F32` `4 B/elem`) for GPU PTX upload.
    #[must_use]
    pub fn b_gpu_bytes(&self) -> &[u8] {
        &self.b_gpu_bytes
    }

    /// `true` when [`Self::b_gpu_bytes`] is encoded as `BF16` (`2 B/elem`), `false` for `F32`.
    #[must_use]
    pub const fn b_gpu_is_bf16(&self) -> bool {
        self.b_gpu_is_bf16
    }

    /// Non-destructive preflight validation for a PEFT LoRA file (`.safetensors`) OR directory
    /// (`adapter_model.safetensors` + optional `adapter_config.json`).
    pub fn preflight_validate_path(path: &Path) -> Result<(), String> {
        if path.is_file() {
            let _ = std::fs::File::open(path)
                .map_err(|e| format!("failed to open LoRA file '{}': {e}", path.display()))?;
            return Ok(());
        }
        if path.is_dir() {
            let st_path = path.join(ADAPTER_MODEL_FILENAME);
            if !st_path.is_file() {
                return Err(format!(
                    "PEFT LoRA directory '{}' is missing '{ADAPTER_MODEL_FILENAME}'",
                    path.display()
                ));
            }
            let _ = std::fs::File::open(&st_path).map_err(|e| {
                format!(
                    "failed to open PEFT LoRA weights '{}': {e}",
                    st_path.display()
                )
            })?;
            let cfg_path = path.join(ADAPTER_CONFIG_FILENAME);
            if cfg_path.is_file() {
                let raw = std::fs::read_to_string(&cfg_path).map_err(|e| {
                    format!(
                        "failed to read PEFT LoRA config '{}': {e}",
                        cfg_path.display()
                    )
                })?;
                let _ = parse_peft_adapter_config_json(&raw)?;
            }
            return Ok(());
        }
        Err(format!(
            "configured lm_head_lora_path '{}' is neither a readable .safetensors file nor a PEFT directory",
            path.display()
        ))
    }

    /// Total decoded `f32` weight bytes resident in RAM (`(A + padded B) * 4 B`).
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        (self.a_row_major.len() + self.vocab_size * self.r_stride) * core::mem::size_of::<f32>()
    }

    /// Apply `logits += scale * (B @ (A @ h_norm))` in-place with **`0 B` heap allocation**.
    ///
    /// Panics if `h_norm.len() < self.hidden_dim()` or `logits.len() < self.vocab_size()`.
    pub fn apply_to_logits(&mut self, h_norm: &[f32], logits: &mut [f32]) {
        let h_dim = self.hidden_dim;
        let v_size = self.vocab_size;
        let r = self.rank;
        let r_stride = self.r_stride;
        assert!(
            h_norm.len() >= h_dim,
            "h_norm len {} < hidden_dim {h_dim}",
            h_norm.len()
        );
        assert!(
            logits.len() >= v_size,
            "logits len {} < vocab_size {v_size}",
            logits.len()
        );

        let h = &h_norm[..h_dim];
        let out = &mut logits[..v_size];
        let scale = self.scale;

        for (k, zk) in self.z.iter_mut().take(r).enumerate() {
            let a_row = &self.a_row_major[k * h_dim..(k + 1) * h_dim];
            *zk = dot_f32_unrolled(a_row, h) * scale;
        }
        for zk in &mut self.z[r..r_stride] {
            *zk = 0.0;
        }

        if let Some(ref pool) = self.pool {
            pool.execute(
                &self.b_main_shard,
                self.main_vocab_end,
                &self.z[..r_stride],
                out,
            );
        } else {
            accum_b_rows_aligned(&self.b_main_shard, &self.z[..r_stride], out);
        }
    }

    /// Checked variant of [`Self::apply_to_logits`] enforcing exact slice lengths fail-closed.
    pub fn try_apply_to_logits(
        &mut self,
        h_norm: &[f32],
        logits: &mut [f32],
    ) -> Result<(), String> {
        if h_norm.len() != self.hidden_dim {
            return Err(format!(
                "h_norm length {} != LoRA hidden_dim {}",
                h_norm.len(),
                self.hidden_dim
            ));
        }
        if logits.len() != self.vocab_size {
            return Err(format!(
                "logits length {} != LoRA vocab_size {}",
                logits.len(),
                self.vocab_size
            ));
        }
        self.apply_to_logits(h_norm, logits);
        Ok(())
    }
}
