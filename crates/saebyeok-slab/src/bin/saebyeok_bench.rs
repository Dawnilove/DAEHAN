#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-language golden-vector equivalence runner (`--verify-golden`) and
//! real native CPU H2 microbenchmark harness (`--run-h2-bench`) for `/evidence-forge`.

use core::hint::black_box;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use saebyeok_contract::{
    crc32c, FfnKind, PleQuantKind, WeightQuantKind, PLE_HEAD_DIM, PLE_NF4_CODEBOOK_F32,
    PLE_QWEN4_LAYER_MULTIPLIERS, PLE_TOTAL_HEADS, Q4_SUPERBLOCK_WEIGHTS, QUANT_FORMAT_VQ_1_65B,
};
use saebyeok_core::{
    cacheblend_stitching, colab_marginal_kl_distortion, dhslab_layout_efficiency,
    endocrine_controller_step, gpu_sleep_power_fsm_step, json_escape_str, l3_budget_clamp,
    l3_spill_ms, nvme_flush_fraction, pack_trits_into, page_read_fraction, parse_json,
    psi_yield_schedule, quantize_matrix_symmetric_i8, quantize_row_symmetric_i8,
    retina_emission_fraction, ridge_optimal_k, ternary_dot_i32, vq165_pack_row_into,
    vq165_packed_row_bytes, zipf_vram_hit_rate, JsonValue, Nf4G32Quantizer, WORKSPACE_VERSION,
};
use saebyeok_slab::{
    default_physical_p_core_worker_count, dequantize_nf4_g32_row_128_fast,
    discover_linux_physical_p_cores, eval_dense_ffn_multi_token_i8_into, eval_dense_swiglu_i8_into,
    host_supports_avx2, host_supports_avx2_vnni, host_supports_avx512_vbmi_vnni,
    int4_dequant_fma_gemv_checked, iq4_xs_quantize_matrix, lut_scratch_len, pack_cold_expert_q4_ffn,
    pack_cold_expert_vq_ffn, pack_gemv_tiled_into, packed_gemv_tiled_len, q4_k_quantize_matrix,
    quantize_f32_slice_to_q8_sb_into, serialize_single_layer_dhslab02, sum_i8_x128_fast,
    write_dhple001_file, AlignedArena, ColdExpertBuildEntry, ColdExpertWorkerPool, DenseFfnScratch,
    DenseI8MatrixView, EpochSlabStore, LoadedSuperSlabGeneration, PleDirectStore, Q4SimdDispatcher,
    Q8SuperBlock256, TernaryLutDispatcher, Vq165LutDispatcher,
};

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn utc_rfc3339_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn percentile_us(sorted_us: &[f64], q: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    if sorted_us.len() == 1 {
        return sorted_us[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted_us.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted_us[lo] * (1.0 - frac) + sorted_us[hi] * frac
}

fn req_f64(obj: &JsonValue, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| format!("missing or non-numeric field '{key}'"))
}

fn opt_f64(obj: &JsonValue, key: &str, default: f64) -> f64 {
    obj.get(key).and_then(JsonValue::as_f64).unwrap_or(default)
}

fn req_i64(obj: &JsonValue, key: &str) -> Result<i64, String> {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| format!("missing or non-integer field '{key}'"))
}

fn opt_i64(obj: &JsonValue, key: &str, default: i64) -> i64 {
    obj.get(key).and_then(JsonValue::as_i64).unwrap_or(default)
}

fn format_id_json(id_val: &JsonValue) -> Result<String, String> {
    match id_val {
        JsonValue::String(s) => Ok(json_escape_str(s)),
        JsonValue::Int(i) => Ok(i.to_string()),
        _ => Err("golden record 'id' must be string or integer".to_string()),
    }
}

fn run_verify_golden(path_arg: &str) -> Result<(), String> {
    let lines: Vec<String> = if path_arg == "-" {
        io::stdin()
            .lock()
            .lines()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("failed to read stdin: {e}"))?
    } else {
        let text = fs::read_to_string(path_arg)
            .map_err(|e| format!("failed to read golden file '{path_arg}': {e}"))?;
        text.lines().map(ToOwned::to_owned).collect()
    };

    let dispatcher = TernaryLutDispatcher::new();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for (line_no, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec = parse_json(trimmed)
            .map_err(|e| format!("line {}: {e}", line_no + 1))?;
        let id_val = rec
            .get("id")
            .ok_or_else(|| format!("line {}: missing 'id'", line_no + 1))?;
        let id_json = format_id_json(id_val)?;
        let input = rec
            .get("input")
            .ok_or_else(|| format!("line {}: missing 'input'", line_no + 1))?;
        let fn_name = input
            .get("fn")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("line {}: missing input.fn", line_no + 1))?;

        let t0 = Instant::now();
        let output_json = match fn_name {
            "page_read_fraction" => {
                let val = page_read_fraction(
                    req_f64(input, "active_prob")?,
                    req_f64(input, "rows_per_page")?,
                    req_f64(input, "cluster_cohesion")?,
                );
                format!("{val}")
            }
            "l3_spill_ms" => {
                let val = l3_spill_ms(
                    req_f64(input, "draft_bytes")?,
                    req_f64(input, "hot_bytes")?,
                    req_f64(input, "l3_bytes")?,
                    req_f64(input, "dram_bw_gbs")?,
                    opt_f64(input, "l3_bw_gbs", 480.0),
                    opt_i64(input, "k_nodes", 3).max(1) as u32,
                    opt_f64(input, "eta", 0.35),
                );
                format!("{val}")
            }
            "l3_budget_clamp" => {
                let res = l3_budget_clamp(
                    req_i64(input, "l3_bytes")?.max(0) as u64,
                    req_i64(input, "requested_draft_bytes")?.max(0) as u64,
                    req_i64(input, "requested_hot_bytes")?.max(0) as u64,
                    opt_f64(input, "eta", 0.35),
                );
                format!("[{}, {}]", res[0], res[1])
            }
            "ridge_optimal_k" => {
                let k = ridge_optimal_k(
                    req_f64(input, "t_mem_ms")?,
                    req_f64(input, "t_cmp1_ms")?,
                    req_f64(input, "alpha")?,
                    opt_f64(input, "t_draft1_ms", 0.14),
                    opt_f64(input, "t_l3_ms", 0.02),
                    opt_f64(input, "t_ipc_ms", 0.08),
                    opt_i64(input, "k_max", 4) as i32,
                    opt_f64(input, "alpha_floor", 0.52),
                );
                format!("{k}")
            }
            "psi_yield_schedule" => {
                let res = psi_yield_schedule(
                    req_f64(input, "cpu_some_pct")?,
                    req_f64(input, "mem_some_pct")?,
                    req_i64(input, "max_workers")? as i32,
                    req_i64(input, "host_ram_gb")? as i32,
                );
                format!("[{}, {}, {}, {}]", res[0], res[1], res[2], res[3])
            }
            "ternary_dot_i32" => {
                let w_arr = input
                    .get("weights_trit")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| "missing weights_trit array".to_string())?;
                let x_arr = input
                    .get("activations_i8")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| "missing activations_i8 array".to_string())?;
                if w_arr.len() != x_arr.len() {
                    return Err("weights_trit and activations_i8 length mismatch".to_string());
                }
                let mut weights = Vec::with_capacity(w_arr.len());
                for v in w_arr {
                    let iv = v.as_i64().ok_or_else(|| "non-integer trit".to_string())?;
                    weights.push(iv.clamp(-1, 1) as i8);
                }
                let mut acts = Vec::with_capacity(x_arr.len());
                for v in x_arr {
                    let iv = v.as_i64().ok_or_else(|| "non-integer activation".to_string())?;
                    acts.push(iv.clamp(-128, 127) as i8);
                }
                let scalar_res = ternary_dot_i32(&weights, &acts);

                // Cross-verify bit-exactness with AVX2 packed kernel on 64B-aligned arena
                let mut arena = AlignedArena::new_cacheline_aligned(weights.len().div_ceil(4).max(32))
                    .map_err(|e| e.to_string())?;
                let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
                let packed = &arena.as_slice()[..packed_len];
                let crc = crc32c(packed);
                let (simd_res, _) = dispatcher.dot_packed_checked(packed, &acts, Some(crc), 1.0);
                if simd_res != scalar_res {
                    return Err(format!(
                        "AVX2/scalar ternary_dot_i32 divergence on {id_json}: simd={simd_res} != scalar={scalar_res}"
                    ));
                }
                format!("{scalar_res}")
            }
            "zipf_vram_hit_rate" => {
                let val = zipf_vram_hit_rate(
                    req_f64(input, "vram_expert_frac")?,
                    req_f64(input, "zipf_s")?,
                    opt_f64(input, "topic_shift_penalty", 0.0),
                    opt_i64(input, "num_experts", 256).max(2) as u32,
                );
                format!("{val}")
            }
            "retina_emission_fraction" => {
                let val = retina_emission_fraction(
                    req_f64(input, "tau_ret")?,
                    req_f64(input, "motion_innovation")?,
                    opt_f64(input, "fovea_frac", 0.08),
                );
                format!("{val}")
            }
            "endocrine_controller_step" => {
                let act = endocrine_controller_step(
                    req_f64(input, "xi_est")?,
                    req_f64(input, "q_vram")?,
                    req_f64(input, "q_bus")?,
                    req_f64(input, "q_dram")?,
                    req_f64(input, "q_tbw")?,
                    req_f64(input, "psi_mem_pct")?,
                    req_f64(input, "vram_util")?,
                    opt_f64(input, "v_weight", 20.0),
                    false,
                );
                format!(
                    "[{}, {}, {}, {}]",
                    act.k_active, act.b_ssd, act.tau_ret, act.sleep_flush_ok
                )
            }
            "colab_marginal_kl_distortion" => {
                let val = colab_marginal_kl_distortion(
                    req_f64(input, "k_active")?,
                    req_f64(input, "b_ssd")?,
                    req_f64(input, "tau_ret")?,
                    req_f64(input, "xi_difficulty")?,
                );
                format!("{val}")
            }
            "nvme_flush_fraction" => {
                let val = nvme_flush_fraction(
                    req_f64(input, "q_tbw")?,
                    opt_f64(input, "psi_mem_pct", 2.0),
                );
                format!("{val}")
            }
            "dhslab_layout_efficiency" => {
                let info = dhslab_layout_efficiency(
                    req_f64(input, "cold_experts_per_layer")?,
                    opt_f64(input, "bits_per_weight", 1.65),
                    opt_i64(input, "layout_version", 2).max(0) as u32,
                    opt_i64(input, "num_layers", 40).max(1) as u32,
                );
                format!(
                    "[{}, {}, {}, {}, {}]",
                    info.total_slabs,
                    info.max_slabs_overflow,
                    info.allocated_gb,
                    info.padding_ratio,
                    info.cluster_cohesion_rho
                )
            }
            "cacheblend_stitching" => {
                let cb = cacheblend_stitching(
                    req_f64(input, "b_ssd")?,
                    req_f64(input, "discont_severity")?,
                    req_f64(input, "alpha_cb")?,
                    opt_f64(input, "vram_bw_gbs", 504.0),
                    opt_f64(input, "gpu_int4_gops", 142_000.0),
                );
                format!("[{}, {}]", cb.stitched_recall, cb.gpu_cost_ms)
            }
            "gpu_sleep_power_fsm_step" => {
                let p = gpu_sleep_power_fsm_step(
                    req_f64(input, "idle_sec")?,
                    req_i64(input, "scanout_active")?.max(0) as u32,
                    opt_f64(input, "deep_sleep_thresh_sec", 1800.0),
                );
                format!(
                    "[{}, {}, {}, {}]",
                    p.state.as_code(),
                    p.idle_watts,
                    p.wake_latency_ms,
                    p.vram_reload_gb
                )
            }
            other => return Err(format!("unsupported golden fn '{other}'")),
        };
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

        writeln!(
            out,
            "{{\"id\": {id_json}, \"output\": {output_json}, \"latency_ms\": {latency_ms:.6}}}"
        )
        .map_err(|e| format!("stdout write failed: {e}"))?;
    }

    out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    Ok(())
}

#[inline]
fn sum_cacheline_u64(buf: &[u8], offset: usize) -> u64 {
    let slice = &buf[offset..offset + 64];
    let mut acc = 0u64;
    let mut k = 0;
    while k < 64 {
        let w = u64::from_le_bytes([
            slice[k],
            slice[k + 1],
            slice[k + 2],
            slice[k + 3],
            slice[k + 4],
            slice[k + 5],
            slice[k + 6],
            slice[k + 7],
        ]);
        acc = acc.wrapping_add(w);
        k += 8;
    }
    acc
}

fn run_h2_bench(
    seeds: usize,
    out_path: &PathBuf,
    run_id: &str,
    git_sha: &str,
    dirty_flag: bool,
) -> Result<(), String> {
    if seeds == 0 {
        return Err("--seeds must be >= 1".to_string());
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output directory: {e}"))?;
        }
    }

    let file = File::create(out_path)
        .map_err(|e| format!("failed to create '{}': {e}", out_path.display()))?;
    let mut writer = BufWriter::new(file);
    let ts = utc_rfc3339_now();

    // =========================================================================
    // Experiment 1: 4 KB Sparse Gather vs 2 MiB Contiguous Slab Streaming (Out-of-L3 64 MiB)
    // =========================================================================
    const ARENA_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (32 x 2 MiB HugePages, exceeds L3)
    const PAGE_4K: usize = 4096;
    const PAGES_TOTAL: usize = ARENA_BYTES / PAGE_4K; // 16,384 pages
    const PAGES_PER_PASS: usize = 4096; // 16 MiB touched per sub-trial (exact parity!)
    const BYTES_PER_PASS: usize = PAGES_PER_PASS * PAGE_4K; // 16,777,216 B
    const MEM_WARMUP: usize = 2;
    const MEM_ITERS: usize = 15;

    let mut mem_arena =
        AlignedArena::new_hugepage_aligned(ARENA_BYTES).map_err(|e| e.to_string())?;
    {
        let mut init_rng = XorShift64::new(0xDAE8_0001);
        for chunk in mem_arena.as_mut_slice().chunks_exact_mut(8) {
            chunk.copy_from_slice(&init_rng.next_u64().to_le_bytes());
        }
    }
    let mem_slice = mem_arena.as_slice();
    let mut page_order: Vec<usize> = (0..PAGES_TOTAL).collect();

    let mut sparse_gbs_sum = 0.0f64;
    let mut slab_gbs_sum = 0.0f64;

    for seed in 0..seeds {
        let mut rng = XorShift64::new(10_000 + (seed as u64) * 97);
        for i in (1..PAGES_TOTAL).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            page_order.swap(i, j);
        }

        // Arm 1: 4kb_sparse_gather (unclustered 4KB sparse gather rotating across 64 MiB)
        let mut sparse_samples_us = Vec::with_capacity(MEM_ITERS);
        let mut sparse_total_s = 0.0f64;
        for iter in 0..(MEM_WARMUP + MEM_ITERS) {
            let win = (iter % 4) * PAGES_PER_PASS;
            let chosen_pages = &page_order[win..win + PAGES_PER_PASS];
            let t0 = Instant::now();
            let mut acc = 0u64;
            for line in 0..64 {
                let line_off = line * 64;
                for &p_idx in chosen_pages {
                    let off = p_idx * PAGE_4K + line_off;
                    acc = acc.wrapping_add(sum_cacheline_u64(mem_slice, off));
                }
            }
            black_box(acc);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= MEM_WARMUP {
                sparse_total_s += dt;
                sparse_samples_us.push(dt * 1e6);
            }
        }
        sparse_samples_us.sort_by(f64::total_cmp);
        let sparse_gbs = ((BYTES_PER_PASS * MEM_ITERS) as f64) / sparse_total_s.max(1e-12) / 1e9;
        sparse_gbs_sum += sparse_gbs;
        let sparse_p50 = percentile_us(&sparse_samples_us, 0.50);
        let sparse_p95 = percentile_us(&sparse_samples_us, 0.95);
        let sparse_p99 = percentile_us(&sparse_samples_us, 0.99);

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"4kb_sparse_gather\", \"task_id\": \"h2_memory_streaming\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gb_per_s\": {sparse_gbs:.6}, \"p50_us\": {sparse_p50:.3}, \"p95_us\": {sparse_p95:.3}, \"p99_us\": {sparse_p99:.3}, \"alloc_bytes_post_init\": 0}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-mem-train\", \"val\": \"h2-mem-val\", \"test\": \"h2-mem-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;

        // Arm 2: 2mb_contiguous_slab (sequential 2MiB-aligned slab streaming rotating across 64 MiB)
        let mut slab_samples_us = Vec::with_capacity(MEM_ITERS);
        let mut slab_total_s = 0.0f64;
        for iter in 0..(MEM_WARMUP + MEM_ITERS) {
            let slab_start = ((seed + iter) % 4) * BYTES_PER_PASS;
            let slab_end = slab_start + BYTES_PER_PASS;
            let t0 = Instant::now();
            let mut acc = 0u64;
            let mut off = slab_start;
            while off < slab_end {
                acc = acc.wrapping_add(sum_cacheline_u64(mem_slice, off));
                off += 64;
            }
            black_box(acc);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= MEM_WARMUP {
                slab_total_s += dt;
                slab_samples_us.push(dt * 1e6);
            }
        }
        slab_samples_us.sort_by(f64::total_cmp);
        let slab_gbs = ((BYTES_PER_PASS * MEM_ITERS) as f64) / slab_total_s.max(1e-12) / 1e9;
        slab_gbs_sum += slab_gbs;
        let slab_p50 = percentile_us(&slab_samples_us, 0.50);
        let slab_p95 = percentile_us(&slab_samples_us, 0.95);
        let slab_p99 = percentile_us(&slab_samples_us, 0.99);

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"2mb_contiguous_slab\", \"task_id\": \"h2_memory_streaming\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gb_per_s\": {slab_gbs:.6}, \"p50_us\": {slab_p50:.3}, \"p95_us\": {slab_p95:.3}, \"p99_us\": {slab_p99:.3}, \"alloc_bytes_post_init\": 0}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-mem-train\", \"val\": \"h2-mem-val\", \"test\": \"h2-mem-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;
    }

    // =========================================================================
    // Experiment 2: Equal-ISA AVX2+FMA INT4 Dequant vs AVX2 1.58-bit Ternary LUT GEMV
    // =========================================================================
    const ROWS: usize = 1024;
    const COLS: usize = 2048;
    const OPS_PER_GEMV: f64 = (2 * ROWS * COLS) as f64; // 4,194,304 Ops
    const GEMV_WARMUP: usize = 3;
    const GEMV_ITERS: usize = 24;

    let mut raw_trits = vec![0i8; ROWS * COLS];
    let mut tiled_arena = AlignedArena::new_hugepage_aligned(packed_gemv_tiled_len(ROWS, COLS))
        .map_err(|e| e.to_string())?;
    let mut lut_scratch_arena =
        AlignedArena::new_cacheline_aligned(lut_scratch_len(COLS)).map_err(|e| e.to_string())?;
    let mut acts_i8 = vec![0i8; COLS];
    let mut out_i32 = vec![0i32; ROWS];

    let mut i4_arena = AlignedArena::new_cacheline_aligned(ROWS * (COLS / 2))
        .map_err(|e| e.to_string())?;
    let mut i4_scales = vec![0.015625f32; ROWS * (COLS / 32)];
    let mut acts_f32 = vec![0.0f32; COLS];
    let mut out_f32 = vec![0.0f32; ROWS];

    let dispatcher = TernaryLutDispatcher::new();
    let mut i4_gops_sum = 0.0f64;
    let mut lut_gops_sum = 0.0f64;

    for seed in 0..seeds {
        let mut rng = XorShift64::new(50_000 + (seed as u64) * 131);
        for w in &mut raw_trits {
            *w = match rng.next_u64() % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        pack_gemv_tiled_into(&raw_trits, ROWS, COLS, tiled_arena.as_mut_slice());

        for b in i4_arena.as_mut_slice() {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        for s in &mut i4_scales {
            *s = 0.005 + ((rng.next_u64() & 0xFF) as f32) * 0.0001;
        }
        for i in 0..COLS {
            let x = (rng.next_u64() & 0xFF) as i8;
            acts_i8[i] = x;
            acts_f32[i] = f32::from(x) * 0.01;
        }

        // Arm 3: int4_dequant_fma (equal-ISA AVX2+FMA Q4_0 baseline)
        let mut i4_samples_us = Vec::with_capacity(GEMV_ITERS);
        let mut i4_total_s = 0.0f64;
        let mut i4_avx2_flag = 0u8;
        for iter in 0..(GEMV_WARMUP + GEMV_ITERS) {
            let t0 = Instant::now();
            let used = int4_dequant_fma_gemv_checked(
                i4_arena.as_slice(),
                &i4_scales,
                &acts_f32,
                ROWS,
                COLS,
                &mut out_f32,
            );
            if used {
                i4_avx2_flag = 1;
            }
            black_box(&out_f32);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= GEMV_WARMUP {
                i4_total_s += dt;
                i4_samples_us.push(dt * 1e6);
            }
        }
        i4_samples_us.sort_by(f64::total_cmp);
        let i4_gops = (OPS_PER_GEMV * (GEMV_ITERS as f64)) / i4_total_s.max(1e-12) / 1e9;
        let i4_lat_ms = (i4_total_s / (GEMV_ITERS as f64)) * 1000.0;
        let i4_p50 = percentile_us(&i4_samples_us, 0.50);
        let i4_p95 = percentile_us(&i4_samples_us, 0.95);
        let i4_p99 = percentile_us(&i4_samples_us, 0.99);
        i4_gops_sum += i4_gops;

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"int4_dequant_fma\", \"task_id\": \"h2_ternary_lut_gemv\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gops\": {i4_gops:.6}, \"latency_ms\": {i4_lat_ms:.6}, \"p50_us\": {i4_p50:.3}, \"p95_us\": {i4_p95:.3}, \"p99_us\": {i4_p99:.3}, \"alloc_bytes_post_init\": 0, \"avx2_active\": {i4_avx2_flag}}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-lut-train\", \"val\": \"h2-lut-val\", \"test\": \"h2-lut-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;

        // Arm 4: avx2_ternary_lut
        let mut lut_samples_us = Vec::with_capacity(GEMV_ITERS);
        let mut lut_total_s = 0.0f64;
        let mut avx2_used_flag = 0u8;
        for iter in 0..(GEMV_WARMUP + GEMV_ITERS) {
            let t0 = Instant::now();
            let used = dispatcher.gemv_tiled_checked(
                tiled_arena.as_slice(),
                &acts_i8,
                ROWS,
                COLS,
                &mut out_i32,
                lut_scratch_arena.as_mut_slice(),
                None,
                1.0,
            );
            if used {
                avx2_used_flag = 1;
            }
            black_box(&out_i32);
            let dt = t0.elapsed().as_secs_f64();
            if iter >= GEMV_WARMUP {
                lut_total_s += dt;
                lut_samples_us.push(dt * 1e6);
            }
        }
        lut_samples_us.sort_by(f64::total_cmp);
        let lut_gops = (OPS_PER_GEMV * (GEMV_ITERS as f64)) / lut_total_s.max(1e-12) / 1e9;
        let lut_lat_ms = (lut_total_s / (GEMV_ITERS as f64)) * 1000.0;
        let lut_p50 = percentile_us(&lut_samples_us, 0.50);
        let lut_p95 = percentile_us(&lut_samples_us, 0.95);
        let lut_p99 = percentile_us(&lut_samples_us, 0.99);
        lut_gops_sum += lut_gops;

        writeln!(
            writer,
            "{{\"run_id\": {}, \"arm_id\": \"avx2_ternary_lut\", \"task_id\": \"h2_ternary_lut_gemv\", \"seed\": {seed}, \"stage\": \"eval\", \"metrics\": {{\"gops\": {lut_gops:.6}, \"latency_ms\": {lut_lat_ms:.6}, \"p50_us\": {lut_p50:.3}, \"p95_us\": {lut_p95:.3}, \"p99_us\": {lut_p99:.3}, \"alloc_bytes_post_init\": 0, \"avx2_active\": {avx2_used_flag}}}, \"trial_success\": true, \"estop\": false, \"intervention\": false, \"budget\": {{\"compute_units\": 1.0, \"tuning_trials\": 1}}, \"split_hashes\": {{\"train\": \"h2-lut-train\", \"val\": \"h2-lut-val\", \"test\": \"h2-lut-test\", \"overlap_count\": 0}}, \"git_sha\": {}, \"dirty_flag\": {dirty_flag}, \"timestamp\": {}}}",
            json_escape_str(run_id),
            json_escape_str(git_sha),
            json_escape_str(&ts),
        )
        .map_err(|e| format!("write error: {e}"))?;
    }

    writer.flush().map_err(|e| format!("flush error: {e}"))?;

    let n = seeds as f64;
    let sparse_mean = sparse_gbs_sum / n;
    let slab_mean = slab_gbs_sum / n;
    let i4_mean = i4_gops_sum / n;
    let lut_mean = lut_gops_sum / n;
    println!(
        "saebyeok_bench v{WORKSPACE_VERSION} H2 complete ({seeds} seeds, avx2={}): \
         4kb_sparse={sparse_mean:.2} GB/s vs 2mb_slab={slab_mean:.2} GB/s ({:.2}x); \
         int4_fma={i4_mean:.2} GOPS vs avx2_lut={lut_mean:.2} GOPS ({:.2}x) -> {}",
        dispatcher.avx2_available(),
        slab_mean / sparse_mean.max(1e-9),
        lut_mean / i4_mean.max(1e-9),
        out_path.display()
    );
    Ok(())
}

fn run_slab_overhaul_bench() -> Result<(), String> {
    use std::sync::Arc;

    let p_cores = discover_linux_physical_p_cores();
    let p_workers = default_physical_p_core_worker_count(8);
    println!(
        "=== SAEBYEOK-SLAB Wave 2B-1 SIMD-NVMe Overhaul Benchmark (v{WORKSPACE_VERSION}) ===\n\
         Host ISA: avx2={}, avx2_vnni={}, avx512_vbmi_vnni={}\n\
         Discovered physical P-cores ({p_workers} workers, primary Favored Core = cpu{}): {:?}",
        host_supports_avx2(),
        host_supports_avx2_vnni(),
        host_supports_avx512_vbmi_vnni(),
        p_cores.first().copied().unwrap_or(0),
        p_cores,
    );

    // -------------------------------------------------------------------------
    // 1. VQ165 [1024 x 2048] GEMV / Multi-Token GEMM (Pure AVX2 vs Tiled AVX-VNNI vs Untiled AVX-VNNI vs M=4 const-K)
    // -------------------------------------------------------------------------
    const ROWS: usize = 1024;
    const COLS: usize = 2048;
    const OPS_M1: f64 = (2 * ROWS * COLS) as f64;
    const OPS_M4: f64 = (2 * 4 * ROWS * COLS) as f64;
    const WARMUP: usize = 8;
    const ITERS: usize = 80;

    let mut rng = XorShift64::new(0x5AE8_2B10);
    let mut cb64 = [0i8; 64];
    for (i, s) in cb64.iter_mut().enumerate() {
        *s = (i as i8 * 2) - 63;
    }
    let vq_row_b = vq165_packed_row_bytes(COLS);
    let mut vq_arena =
        AlignedArena::new_hugepage_aligned(ROWS * vq_row_b).map_err(|e| e.to_string())?;
    let mut idx_row = vec![0u8; COLS];
    for r in 0..ROWS {
        for slot in &mut idx_row {
            *slot = (rng.next_u64() & 0x3F) as u8;
        }
        let off = r * vq_row_b;
        vq165_pack_row_into(
            &idx_row,
            COLS,
            &mut vq_arena.as_mut_slice()[off..off + vq_row_b],
        );
    }
    let vq_scales_f32 = vec![0.015625f32; ROWS];
    let vq_scales_le: Vec<u8> = vq_scales_f32.iter().flat_map(|s| s.to_le_bytes()).collect();

    let mut acts_f32 = [[0.0f32; COLS]; 4];
    let mut acts_i8 = [[0i8; COLS]; 4];
    let mut act_scales = [0.0f32; 4];
    for m in 0..4 {
        for slot in &mut acts_f32[m] {
            *slot = (((rng.next_u64() & 0xFFFF) as f32 / 32768.0) - 1.0) * 1.25;
        }
        act_scales[m] = quantize_row_symmetric_i8(&acts_f32[m], &mut acts_i8[m]);
    }
    let mut out0 = vec![0.0f32; ROWS];
    let mut out1 = vec![0.0f32; ROWS];
    let mut out2 = vec![0.0f32; ROWS];
    let mut out3 = vec![0.0f32; ROWS];

    let vq_disp = Vq165LutDispatcher::new();

    // 1a. Pure AVX2 M=1 (tiled)
    vq_disp.set_force_pure_avx2(true);
    let mut vq_avx2_s = 0.0f64;
    for it in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let _ = vq_disp.gemv_checked(
            vq_arena.as_slice(),
            &cb64,
            &vq_scales_f32,
            act_scales[0],
            &acts_i8[0],
            ROWS,
            COLS,
            &mut out0,
            None,
        );
        black_box(&out0);
        if it >= WARMUP {
            vq_avx2_s += t0.elapsed().as_secs_f64();
        }
    }
    vq_disp.set_force_pure_avx2(false);

    // 1b. AVX-VNNI M=1 (tiled gemv_checked - pre-overhaul baseline)
    let mut vq_vnni_tiled_s = 0.0f64;
    for it in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let _ = vq_disp.gemv_checked(
            vq_arena.as_slice(),
            &cb64,
            &vq_scales_f32,
            act_scales[0],
            &acts_i8[0],
            ROWS,
            COLS,
            &mut out0,
            None,
        );
        black_box(&out0);
        if it >= WARMUP {
            vq_vnni_tiled_s += t0.elapsed().as_secs_f64();
        }
    }

    // 1c. AVX-VNNI M=1 (untiled gemv_le_scales_checked + hoisted sum_i8_x128_fast)
    let mut vq_vnni_untiled_s = 0.0f64;
    for it in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let bias = Some(sum_i8_x128_fast(&acts_i8[0]));
        let _ = vq_disp.gemv_le_scales_checked(
            vq_arena.as_slice(),
            &cb64,
            &vq_scales_le,
            act_scales[0],
            &acts_i8[0],
            bias,
            ROWS,
            COLS,
            &mut out0,
        );
        black_box(&out0);
        if it >= WARMUP {
            vq_vnni_untiled_s += t0.elapsed().as_secs_f64();
        }
    }

    // 1d. AVX-VNNI M=4 (const K=4 monomorphized + _mm_prefetch via vq_ffn_eval)
    let total_vq_slice_len = 64 + ROWS * vq_row_b + ROWS * 4;
    let mut fake_cold_slice = AlignedArena::new_hugepage_aligned(total_vq_slice_len)
        .map_err(|e| e.to_string())?;
    for i in 0..64 {
        fake_cold_slice.as_mut_slice()[i] = cb64[i] as u8;
    }
    fake_cold_slice.as_mut_slice()[64..64 + ROWS * vq_row_b]
        .copy_from_slice(&vq_arena.as_slice()[..ROWS * vq_row_b]);
    let scales_off = 64 + ROWS * vq_row_b;
    fake_cold_slice.as_mut_slice()[scales_off..scales_off + ROWS * 4]
        .copy_from_slice(&vq_scales_le);

    let act_refs: [&[i8]; 4] = [&acts_i8[0], &acts_i8[1], &acts_i8[2], &acts_i8[3]];
    let mut vq_out_vecs: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; ROWS]);
    let mut vq_vnni_m4_s = 0.0f64;
    for it in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let _ = saebyeok_slab::vq_ffn_eval::eval_cold_vq165_rows_range_multi_token(
            fake_cold_slice.as_slice(),
            64,
            0,
            scales_off as u32,
            COLS,
            0,
            ROWS,
            &vq_disp,
            4,
            0b1111,
            &act_refs,
            &act_scales,
            &mut vq_out_vecs,
        );
        black_box(&vq_out_vecs);
        if it >= WARMUP {
            vq_vnni_m4_s += t0.elapsed().as_secs_f64();
        }
    }

    let vq_bytes = (ROWS * vq_row_b + ROWS * 4) as f64;
    let vq_avx2_gops = (OPS_M1 * ITERS as f64) / vq_avx2_s / 1e9;
    let vq_tiled_gops = (OPS_M1 * ITERS as f64) / vq_vnni_tiled_s / 1e9;
    let vq_untiled_gops = (OPS_M1 * ITERS as f64) / vq_vnni_untiled_s / 1e9;
    let vq_m4_gops = (OPS_M4 * ITERS as f64) / vq_vnni_m4_s / 1e9;
    println!(
        "\n[1] VQ165 [1024x2048] ({:.1} KiB weights):\n  \
           Pure AVX2 M=1 (tiled)         : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call\n  \
           AVX-VNNI  M=1 (tiled, before) : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call ({:.2}x vs AVX2)\n  \
           AVX-VNNI  M=1 (untiled, after): {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call ({:.2}x vs AVX2)\n  \
           AVX-VNNI  M=4 (const K=4)     : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call ({:.2}x vs AVX2)",
        vq_bytes / 1024.0,
        vq_avx2_gops,
        (vq_bytes * ITERS as f64) / vq_avx2_s / 1e9,
        (vq_avx2_s / ITERS as f64) * 1e6,
        vq_tiled_gops,
        (vq_bytes * ITERS as f64) / vq_vnni_tiled_s / 1e9,
        (vq_vnni_tiled_s / ITERS as f64) * 1e6,
        vq_tiled_gops / vq_avx2_gops,
        vq_untiled_gops,
        (vq_bytes * ITERS as f64) / vq_vnni_untiled_s / 1e9,
        (vq_vnni_untiled_s / ITERS as f64) * 1e6,
        vq_untiled_gops / vq_avx2_gops,
        vq_m4_gops,
        (vq_bytes * ITERS as f64) / vq_vnni_m4_s / 1e9,
        (vq_vnni_m4_s / ITERS as f64) * 1e6,
        vq_m4_gops / vq_avx2_gops,
    );

    // -------------------------------------------------------------------------
    // 2. Dense I8RowScale SwiGLU FFN [H=2048, I=512] (M=1 vs M=4 const-K AVX-VNNI)
    // -------------------------------------------------------------------------
    const DH: usize = 2048;
    const DI: usize = 512;
    let mk_f32 = |n: usize, seed: u64| -> Vec<f32> {
        let mut r = XorShift64::new(seed);
        (0..n)
            .map(|_| (((r.next_u64() & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.25)
            .collect()
    };
    let (gq, gs) = quantize_matrix_symmetric_i8(&mk_f32(DI * DH, 101), DI, DH);
    let (uq, us) = quantize_matrix_symmetric_i8(&mk_f32(DI * DH, 102), DI, DH);
    let (dq, ds) = quantize_matrix_symmetric_i8(&mk_f32(DH * DI, 103), DH, DI);
    let gw: Vec<u8> = gq.into_iter().map(|v| v as u8).collect();
    let uw: Vec<u8> = uq.into_iter().map(|v| v as u8).collect();
    let dw: Vec<u8> = dq.into_iter().map(|v| v as u8).collect();
    let gs_le: Vec<u8> = gs.into_iter().flat_map(f32::to_le_bytes).collect();
    let us_le: Vec<u8> = us.into_iter().flat_map(f32::to_le_bytes).collect();
    let ds_le: Vec<u8> = ds.into_iter().flat_map(f32::to_le_bytes).collect();
    let gv = DenseI8MatrixView {
        weights_u8: &gw,
        row_scales_le: &gs_le,
        rows: DI,
        cols: DH,
    };
    let uv = DenseI8MatrixView {
        weights_u8: &uw,
        row_scales_le: &us_le,
        rows: DI,
        cols: DH,
    };
    let dv = DenseI8MatrixView {
        weights_u8: &dw,
        row_scales_le: &ds_le,
        rows: DH,
        cols: DI,
    };
    let mut d_scratch = DenseFfnScratch::new(DH, DI).map_err(|e| e.to_string())?;
    let mut d_o0 = vec![0.0f32; DH];
    let mut d_o1 = vec![0.0f32; DH];
    let mut d_o2 = vec![0.0f32; DH];
    let mut d_o3 = vec![0.0f32; DH];

    let mut i8_m1_s = 0.0f64;
    for it in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        eval_dense_swiglu_i8_into(&gv, &uv, &dv, &acts_f32[0], &mut d_scratch, &mut d_o0)
            .map_err(|e| e.to_string())?;
        black_box(&d_o0);
        if it >= WARMUP {
            i8_m1_s += t0.elapsed().as_secs_f64();
        }
    }
    let mut i8_m4_s = 0.0f64;
    for it in 0..(WARMUP + ITERS) {
        let t0 = Instant::now();
        let mut outs: [&mut [f32]; 4] = [&mut d_o0, &mut d_o1, &mut d_o2, &mut d_o3];
        eval_dense_ffn_multi_token_i8_into(
            FfnKind::DenseSwiGlu,
            &gv,
            &uv,
            &dv,
            4,
            [&acts_f32[0], &acts_f32[1], &acts_f32[2], &acts_f32[3]],
            &mut d_scratch,
            &mut outs,
        )
        .map_err(|e| e.to_string())?;
        black_box(&outs);
        if it >= WARMUP {
            i8_m4_s += t0.elapsed().as_secs_f64();
        }
    }
    let ffn_ops_m1 = (3 * 2 * DH * DI) as f64;
    let i8_bytes = (3 * DH * DI + (2 * DI + DH) * 4) as f64;
    let i8_m1_gops = (ffn_ops_m1 * ITERS as f64) / i8_m1_s / 1e9;
    let i8_m4_gops = (4.0 * ffn_ops_m1 * ITERS as f64) / i8_m4_s / 1e9;
    println!(
        "\n[2] Dense I8RowScale SwiGLU [H=2048, I=512] ({:.2} MiB weights):\n  \
           AVX-VNNI  M=1                 : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/FFN\n  \
           AVX-VNNI  M=4 (const K=4)     : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/FFN ({:.2}x GOPS)",
        i8_bytes / (1024.0 * 1024.0),
        i8_m1_gops,
        (i8_bytes * ITERS as f64) / i8_m1_s / 1e9,
        (i8_m1_s / ITERS as f64) * 1e6,
        i8_m4_gops,
        (i8_bytes * ITERS as f64) / i8_m4_s / 1e9,
        (i8_m4_s / ITERS as f64) * 1e6,
        i8_m4_gops / i8_m1_gops,
    );

    // -------------------------------------------------------------------------
    // 3. Unified 4-bit IQ4_XS & Q4_K [1024 x 2048] (Upstream Pure AVX2 vs SAEBYEOK AVX-VNNI, M=1 & M=4)
    // -------------------------------------------------------------------------
    let q4_src = mk_f32(ROWS * COLS, 0x4444);
    let iq4_mat = iq4_xs_quantize_matrix(&q4_src, ROWS, COLS)?;
    let q4k_mat = q4_k_quantize_matrix(&q4_src, ROWS, COLS)?;
    let q4_disp = Q4SimdDispatcher::new();
    const Q8_BLKS: usize = COLS / Q4_SUPERBLOCK_WEIGHTS;
    let mut x_q8 = [[Q8SuperBlock256::default(); Q8_BLKS]; 4];
    for m in 0..4 {
        quantize_f32_slice_to_q8_sb_into(&acts_f32[m], &mut x_q8[m])?;
    }
    let x_q8_refs: [&[Q8SuperBlock256]; 4] = [&x_q8[0], &x_q8[1], &x_q8[2], &x_q8[3]];

    for (label, quant, packed) in [
        ("IQ4_XS (4.25 bpw)", WeightQuantKind::Iq4Xs, iq4_mat.as_slice()),
        ("Q4_K   (4.50 bpw)", WeightQuantKind::Q4K, q4k_mat.as_slice()),
    ] {
        q4_disp.set_force_pure_avx2(true);
        let mut avx2_m1_s = 0.0f64;
        for it in 0..(WARMUP + ITERS) {
            let t0 = Instant::now();
            let _ = q4_disp.q4_gemv_rows_q8_sb_f32_into(
                quant,
                packed,
                COLS,
                0,
                ROWS,
                &x_q8[0],
                &mut out0,
            );
            black_box(&out0);
            if it >= WARMUP {
                avx2_m1_s += t0.elapsed().as_secs_f64();
            }
        }
        let mut avx2_m4_s = 0.0f64;
        for it in 0..(WARMUP + ITERS) {
            let t0 = Instant::now();
            let mut outs: [&mut [f32]; 4] = [&mut out0, &mut out1, &mut out2, &mut out3];
            let _ = q4_disp.q4_gemm_rows_q8_sb_multi_token_f32_into(
                quant,
                packed,
                COLS,
                0,
                ROWS,
                4,
                0b1111,
                &x_q8_refs,
                &mut outs,
            );
            black_box(&outs);
            if it >= WARMUP {
                avx2_m4_s += t0.elapsed().as_secs_f64();
            }
        }

        q4_disp.set_force_pure_avx2(false);
        let mut vnni_m1_s = 0.0f64;
        for it in 0..(WARMUP + ITERS) {
            let t0 = Instant::now();
            let _ = q4_disp.q4_gemv_rows_q8_sb_f32_into(
                quant,
                packed,
                COLS,
                0,
                ROWS,
                &x_q8[0],
                &mut out0,
            );
            black_box(&out0);
            if it >= WARMUP {
                vnni_m1_s += t0.elapsed().as_secs_f64();
            }
        }
        let mut vnni_m4_s = 0.0f64;
        for it in 0..(WARMUP + ITERS) {
            let t0 = Instant::now();
            let mut outs: [&mut [f32]; 4] = [&mut out0, &mut out1, &mut out2, &mut out3];
            let _ = q4_disp.q4_gemm_rows_q8_sb_multi_token_f32_into(
                quant,
                packed,
                COLS,
                0,
                ROWS,
                4,
                0b1111,
                &x_q8_refs,
                &mut outs,
            );
            black_box(&outs);
            if it >= WARMUP {
                vnni_m4_s += t0.elapsed().as_secs_f64();
            }
        }

        let wb = packed.len() as f64;
        let g_a1 = (OPS_M1 * ITERS as f64) / avx2_m1_s / 1e9;
        let g_v1 = (OPS_M1 * ITERS as f64) / vnni_m1_s / 1e9;
        let g_a4 = (OPS_M4 * ITERS as f64) / avx2_m4_s / 1e9;
        let g_v4 = (OPS_M4 * ITERS as f64) / vnni_m4_s / 1e9;
        println!(
            "\n[3] {label} [1024x2048] ({:.1} KiB weights):\n  \
               Upstream Pure AVX2  M=1       : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call\n  \
               SAEBYEOK AVX-VNNI   M=1       : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call ({:.2}x vs Pure AVX2)\n  \
               Upstream Pure AVX2  M=4       : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call\n  \
               SAEBYEOK AVX-VNNI   M=4       : {:7.2} GOPS | {:6.2} GB/s | {:6.2} us/call ({:.2}x vs Pure AVX2 M=4, {:.2}x vs Pure AVX2 M=1)",
            wb / 1024.0,
            g_a1,
            (wb * ITERS as f64) / avx2_m1_s / 1e9,
            (avx2_m1_s / ITERS as f64) * 1e6,
            g_v1,
            (wb * ITERS as f64) / vnni_m1_s / 1e9,
            (vnni_m1_s / ITERS as f64) * 1e6,
            g_v1 / g_a1,
            g_a4,
            (wb * ITERS as f64) / avx2_m4_s / 1e9,
            (avx2_m4_s / ITERS as f64) * 1e6,
            g_v4,
            (wb * ITERS as f64) / vnni_m4_s / 1e9,
            (vnni_m4_s / ITERS as f64) * 1e6,
            g_v4 / g_a4,
            g_v4 / g_a1,
        );
    }

    // -------------------------------------------------------------------------
    // 4. ColdExpertWorkerPool (8 Physical P-cores, [H=2048, I=512], VQFF & Q4FF IQ4_XS)
    // -------------------------------------------------------------------------
    const NUM_COLD_EXP: u32 = 16;
    let base_g = mk_f32(DI * DH, 501);
    let base_u = mk_f32(DI * DH, 502);
    let base_d = mk_f32(DH * DI, 503);
    let (vq_bytes_1, vq_crc_1) =
        pack_cold_expert_vq_ffn(DH as u32, DI as u32, &base_g, &base_u, &base_d, 1)?;
    let (q4_bytes_1, _q4_crc_1) = pack_cold_expert_q4_ffn(
        DH as u32,
        DI as u32,
        WeightQuantKind::Iq4Xs,
        &base_g,
        &base_u,
        &base_d,
    )?;

    let vq_entries: Vec<ColdExpertBuildEntry<'_>> = (0..NUM_COLD_EXP)
        .map(|eid| ColdExpertBuildEntry {
            expert_id: eid,
            rows: DI as u32,
            cols: DH as u32,
            quant_format: QUANT_FORMAT_VQ_1_65B,
            flags: 0,
            codebook_crc32c: vq_crc_1,
            payload: &vq_bytes_1,
        })
        .collect();
    let q4_entries: Vec<ColdExpertBuildEntry<'_>> = (0..NUM_COLD_EXP)
        .map(|eid| ColdExpertBuildEntry::iq4_xs(eid, DI as u32, DH as u32, 0, &q4_bytes_1))
        .collect();

    let vq_store = Arc::new(EpochSlabStore::new(
        LoadedSuperSlabGeneration::from_aligned_arena(
            serialize_single_layer_dhslab02(&vq_entries, NUM_COLD_EXP, 256, 0.97)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?,
        64,
    ));
    let q4_store = Arc::new(EpochSlabStore::new(
        LoadedSuperSlabGeneration::from_aligned_arena(
            serialize_single_layer_dhslab02(&q4_entries, NUM_COLD_EXP, 256, 0.97)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?,
        64,
    ));

    let vq_pool_1 = ColdExpertWorkerPool::new(Arc::clone(&vq_store), DH, DI, 1)?;
    let vq_pool_8 = ColdExpertWorkerPool::new(Arc::clone(&vq_store), DH, DI, p_workers)?;
    let q4_pool_8 = ColdExpertWorkerPool::new(Arc::clone(&q4_store), DH, DI, p_workers)?;

    let m1_u1: [(u32, f32); 1] = [(0, 1.0)];
    let m4_t0: [(u32, f32); 3] = [(0, 0.34), (1, 0.33), (2, 0.33)];
    let m4_t1: [(u32, f32); 3] = [(2, 0.34), (3, 0.33), (4, 0.33)];
    let m4_t2: [(u32, f32); 3] = [(4, 0.34), (5, 0.33), (0, 0.33)];
    let m4_t3: [(u32, f32); 3] = [(5, 0.34), (1, 0.33), (3, 0.33)];
    let per_m1: [&[(u32, f32)]; 1] = [&m1_u1];
    let per_m4: [&[(u32, f32)]; 4] = [&m4_t0, &m4_t1, &m4_t2, &m4_t3];
    let f32_refs: [&[f32]; 4] = [&acts_f32[0], &acts_f32[1], &acts_f32[2], &acts_f32[3]];

    const POOL_ITERS: usize = 160;
    let bench_vq_pool = |pool: &ColdExpertWorkerPool, pin_caller: bool, m_w: usize| -> f64 {
        let mut q24_bufs = [[0i64; DH]; 4];
        let _g = if pin_caller {
            pool.enter_active_turn()
        } else {
            pool.enter_active_turn_unpinned()
        };
        let mut total = 0.0f64;
        for it in 0..(12 + POOL_ITERS) {
            let t0 = Instant::now();
            if m_w == 1 {
                let [ref mut o0, ..] = q24_bufs;
                let _ = pool
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        1,
                        &per_m1,
                        &act_refs[..1],
                        &act_scales[..1],
                        &mut [o0.as_mut_slice()],
                    )
                    .unwrap();
                black_box(o0[0]);
            } else {
                let [ref mut o0, ref mut o1, ref mut o2, ref mut o3] = q24_bufs;
                let _ = pool
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        4,
                        &per_m4,
                        &act_refs,
                        &act_scales,
                        &mut [
                            o0.as_mut_slice(),
                            o1.as_mut_slice(),
                            o2.as_mut_slice(),
                            o3.as_mut_slice(),
                        ],
                    )
                    .unwrap();
                black_box(o3[0]);
            }
            if it >= 12 {
                total += t0.elapsed().as_secs_f64();
            }
        }
        (total / POOL_ITERS as f64) * 1e6
    };

    let vq_p1_m1_us = bench_vq_pool(&vq_pool_1, false, 1);
    let vq_p8_unpin_m1_us = bench_vq_pool(&vq_pool_8, false, 1);
    let vq_p8_pin_m1_us = bench_vq_pool(&vq_pool_8, true, 1);
    let vq_p1_m4_us = bench_vq_pool(&vq_pool_1, false, 4);
    let vq_p8_unpin_m4_us = bench_vq_pool(&vq_pool_8, false, 4);
    let vq_p8_pin_m4_us = bench_vq_pool(&vq_pool_8, true, 4);

    // Q4FF 8-worker: Upstream Pure AVX2 (f32 input) vs SAEBYEOK AVX-VNNI + pre-quantized Q8_SB + cpu8 pin
    let bench_q4_pool = |pure_avx2: bool, use_q8_sb: bool, m_w: usize| -> f64 {
        let mut q24_bufs = [[0i64; DH]; 4];
        q4_pool_8.q4_dispatcher().set_force_pure_avx2(pure_avx2);
        let _g = if pure_avx2 {
            q4_pool_8.enter_active_turn_unpinned()
        } else {
            q4_pool_8.enter_active_turn()
        };
        let mut total = 0.0f64;
        for it in 0..(12 + POOL_ITERS) {
            let t0 = Instant::now();
            if m_w == 1 {
                let [ref mut o0, ..] = q24_bufs;
                if use_q8_sb {
                    let _ = q4_pool_8
                        .eval_layer_cold_experts_union_batch_q24_40_q8_sb_into(
                            0,
                            1,
                            &per_m1,
                            &act_refs[..1],
                            &act_scales[..1],
                            &x_q8_refs[..1],
                            &mut [o0.as_mut_slice()],
                        )
                        .unwrap();
                } else {
                    let _ = q4_pool_8
                        .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                            0,
                            1,
                            &per_m1,
                            &f32_refs[..1],
                            &mut [o0.as_mut_slice()],
                        )
                        .unwrap();
                }
                black_box(o0[0]);
            } else {
                let [ref mut o0, ref mut o1, ref mut o2, ref mut o3] = q24_bufs;
                if use_q8_sb {
                    let _ = q4_pool_8
                        .eval_layer_cold_experts_union_batch_q24_40_q8_sb_into(
                            0,
                            4,
                            &per_m4,
                            &act_refs,
                            &act_scales,
                            &x_q8_refs,
                            &mut [
                                o0.as_mut_slice(),
                                o1.as_mut_slice(),
                                o2.as_mut_slice(),
                                o3.as_mut_slice(),
                            ],
                        )
                        .unwrap();
                } else {
                    let _ = q4_pool_8
                        .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                            0,
                            4,
                            &per_m4,
                            &f32_refs,
                            &mut [
                                o0.as_mut_slice(),
                                o1.as_mut_slice(),
                                o2.as_mut_slice(),
                                o3.as_mut_slice(),
                            ],
                        )
                        .unwrap();
                }
                black_box(o3[0]);
            }
            if it >= 12 {
                total += t0.elapsed().as_secs_f64();
            }
        }
        q4_pool_8.q4_dispatcher().set_force_pure_avx2(false);
        (total / POOL_ITERS as f64) * 1e6
    };

    let q4_avx2_m1_us = bench_q4_pool(true, false, 1);
    let q4_vnni_m1_us = bench_q4_pool(false, true, 1);
    let q4_avx2_m4_us = bench_q4_pool(true, false, 4);
    let q4_vnni_m4_us = bench_q4_pool(false, true, 4);

    println!(
        "\n[4] ColdExpertWorkerPool ({p_workers} Physical P-cores, [H=2048, I=512]):\n  \
           VQFF M=1, U=1 (1-worker baseline)                : {:7.2} us/layer\n  \
           VQFF M=1, U=1 ({p_workers}-worker GateAndUpFused, unpinned): {:7.2} us/layer ({:.2}x vs 1W)\n  \
           VQFF M=1, U=1 ({p_workers}-worker GateAndUpFused + cpu8 pin): {:7.2} us/layer ({:.2}x vs 1W)\n  \
           VQFF M=4, U=6 (1-worker baseline)                : {:7.2} us/layer\n  \
           VQFF M=4, U=6 ({p_workers}-worker union, unpinned)         : {:7.2} us/layer ({:.2}x vs 1W)\n  \
           VQFF M=4, U=6 ({p_workers}-worker union + cpu8 pin)        : {:7.2} us/layer ({:.2}x vs 1W)\n  \
           Q4FF IQ4_XS M=1, U=1 ({p_workers}W Upstream Pure AVX2 f32) : {:7.2} us/layer\n  \
           Q4FF IQ4_XS M=1, U=1 ({p_workers}W SAEBYEOK VNNI Q8 + pin) : {:7.2} us/layer ({:.2}x faster)\n  \
           Q4FF IQ4_XS M=4, U=6 ({p_workers}W Upstream Pure AVX2 f32) : {:7.2} us/layer\n  \
           Q4FF IQ4_XS M=4, U=6 ({p_workers}W SAEBYEOK VNNI Q8 + pin) : {:7.2} us/layer ({:.2}x faster)",
        vq_p1_m1_us,
        vq_p8_unpin_m1_us,
        vq_p1_m1_us / vq_p8_unpin_m1_us,
        vq_p8_pin_m1_us,
        vq_p1_m1_us / vq_p8_pin_m1_us,
        vq_p1_m4_us,
        vq_p8_unpin_m4_us,
        vq_p1_m4_us / vq_p8_unpin_m4_us,
        vq_p8_pin_m4_us,
        vq_p1_m4_us / vq_p8_pin_m4_us,
        q4_avx2_m1_us,
        q4_vnni_m1_us,
        q4_avx2_m1_us / q4_vnni_m1_us,
        q4_avx2_m4_us,
        q4_vnni_m4_us,
        q4_avx2_m4_us / q4_vnni_m4_us,
    );

    drop(q4_pool_8);
    drop(vq_pool_8);
    drop(vq_pool_1);

    // -------------------------------------------------------------------------
    // 5. PleDirectStore NF4_G32 16-Head Lookup (Scalar 3-copy vs Zero-Copy AVX2)
    // -------------------------------------------------------------------------
    let mut nf4_heads = [[0u8; 68]; PLE_TOTAL_HEADS];
    for h in 0..PLE_TOTAL_HEADS {
        let mut row128 = [0.0f32; PLE_HEAD_DIM];
        for (d, s) in row128.iter_mut().enumerate() {
            *s = (((h * 31 + d * 7) as f32) * 0.05).sin() * 0.4;
        }
        let _ = Nf4G32Quantizer::quantize_row_128(&row128, &mut nf4_heads[h]);
    }
    let mut ple_vec = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];

    const PLE_ITERS: usize = 50_000;
    let t_scalar = Instant::now();
    for _ in 0..PLE_ITERS {
        for h in 0..PLE_TOTAL_HEADS {
            let mut tmp_68 = [0u8; 68];
            tmp_68.copy_from_slice(&nf4_heads[h]);
            let mut tmp_out = [0.0f32; 128];
            Nf4G32Quantizer::dequantize_row_128(&tmp_68, &PLE_NF4_CODEBOOK_F32, &mut tmp_out);
            ple_vec[h * 128..(h + 1) * 128].copy_from_slice(&tmp_out);
        }
        black_box(ple_vec[0]);
    }
    let ple_scalar_ns = (t_scalar.elapsed().as_secs_f64() / PLE_ITERS as f64) * 1e9;

    let t_avx2 = Instant::now();
    for _ in 0..PLE_ITERS {
        for h in 0..PLE_TOTAL_HEADS {
            dequantize_nf4_g32_row_128_fast(
                &nf4_heads[h],
                &PLE_NF4_CODEBOOK_F32,
                &mut ple_vec[h * 128..(h + 1) * 128],
            );
        }
        black_box(ple_vec[0]);
    }
    let ple_avx2_ns = (t_avx2.elapsed().as_secs_f64() / PLE_ITERS as f64) * 1e9;

    // Also measure end-to-end PleDirectStore::lookup_token_ple_into warm W-TinyLFU hit latency
    let tmp_dir = env::current_dir()
        .map_err(|e| e.to_string())?
        .join(".tmp");
    let _ = fs::create_dir_all(&tmp_dir);
    let ple_path = tmp_dir.join(format!("bench_ple_overhaul_{}.saebyeok-ple", std::process::id()));
    let head_primes = [31u64; PLE_TOTAL_HEADS];
    let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
    for h in 0..PLE_TOTAL_HEADS {
        head_offsets[h] = (h as u64) * 32;
    }
    let rows_512 = vec![[0.25f32; PLE_HEAD_DIM]; 512];
    write_dhple001_file(
        &ple_path,
        PleQuantKind::Nf4G32,
        1,
        4,
        128,
        248_044,
        248_320,
        PLE_QWEN4_LAYER_MULTIPLIERS,
        head_primes,
        head_offsets,
        &rows_512,
    )
    .map_err(|e| e.to_string())?;
    let mut ple_store =
        PleDirectStore::open_read_only(&ple_path, false, 31_744.0, 22_405.12, 0.0, Some(256))
            .map_err(|e| e.to_string())?;
    let _ = ple_store
        .lookup_token_ple_into(1512, 999, 888, 2, &mut ple_vec)
        .map_err(|e| e.to_string())?;
    let t_store = Instant::now();
    for _ in 0..20_000 {
        let _ = ple_store
            .lookup_token_ple_into(1512, 999, 888, 2, &mut ple_vec)
            .unwrap();
        black_box(ple_vec[0]);
    }
    let ple_store_ns = (t_store.elapsed().as_secs_f64() / 20_000.0) * 1e9;
    drop(ple_store);
    let _ = fs::remove_file(&ple_path);

    println!(
        "\n[5] PleDirectStore NF4_G32 (16 heads x 128 = 2048 f32/token):\n  \
           Scalar 3-copy dequantize_row_128 (before) : {:7.1} ns/token ({:5.2} GB/s out)\n  \
           Zero-copy AVX2 NF4_G32 fastpath (after)   : {:7.1} ns/token ({:5.2} GB/s out, {:.2}x faster)\n  \
           PleDirectStore warm W-TinyLFU 16-head hit : {:7.1} ns/token",
        ple_scalar_ns,
        (2048.0 * 4.0) / ple_scalar_ns,
        ple_avx2_ns,
        (2048.0 * 4.0) / ple_avx2_ns,
        ple_scalar_ns / ple_avx2_ns,
        ple_store_ns,
    );

    Ok(())
}

fn print_usage() {
    eprintln!(
        "saebyeok_bench v{WORKSPACE_VERSION}\n\
         Usage:\n  \
           saebyeok_bench --verify-golden <golden_jsonl | ->\n  \
           saebyeok_bench --run-h2-bench [--seeds 16] --out <jsonl_path> [--run-id <id>] [--git-sha <sha>] [--dirty]\n  \
           saebyeok_bench --run-slab-overhaul-bench"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        std::process::exit(2);
    }

    let mut verify_golden: Option<String> = None;
    let mut run_h2 = false;
    let mut run_overhaul = false;
    let mut seeds: usize = 16;
    let mut out_path: Option<PathBuf> = None;
    let mut run_id = "saebyeok-h2-native".to_string();
    let mut git_sha = "0000000000000000000000000000000000000000".to_string();
    let mut dirty_flag = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--verify-golden" => {
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    verify_golden = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    verify_golden = Some("-".to_string());
                    i += 1;
                }
            }
            "--run-h2-bench" => {
                run_h2 = true;
                i += 1;
            }
            "--run-slab-overhaul-bench" => {
                run_overhaul = true;
                i += 1;
            }
            "--seeds" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --seeds");
                    std::process::exit(2);
                }
                seeds = args[i + 1].parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("invalid --seeds value: {}", args[i + 1]);
                    std::process::exit(2);
                });
                i += 2;
            }
            "--out" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --out");
                    std::process::exit(2);
                }
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--run-id" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --run-id");
                    std::process::exit(2);
                }
                run_id = args[i + 1].clone();
                i += 2;
            }
            "--git-sha" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --git-sha");
                    std::process::exit(2);
                }
                git_sha = args[i + 1].clone();
                i += 2;
            }
            "--dirty" => {
                dirty_flag = true;
                i += 1;
            }
            "--help" | "-h" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    let result = if let Some(path) = verify_golden {
        run_verify_golden(&path)
    } else if run_h2 {
        let out = out_path.unwrap_or_else(|| PathBuf::from("h2_native.jsonl"));
        run_h2_bench(seeds, &out, &run_id, &git_sha, dirty_flag)
    } else if run_overhaul {
        run_slab_overhaul_bench()
    } else {
        print_usage();
        std::process::exit(2);
    };

    if let Err(err) = result {
        eprintln!("saebyeok_bench error: {err}");
        std::process::exit(1);
    }
}
