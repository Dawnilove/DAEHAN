#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Live `E3` hardware verification harness for `ETHOS.md` Clauses 8–10 (`A1 + C2`):
//! - Clause 8: Steady-state `>= 12%` free VRAM floor + external `+1.5 GiB` spike 1-turn `cuMemFree`
//!   shrink (`0` OOM) + post-spike re-expansion (coordinated via optional signal files).
//! - Clause 9 & 10: `90+ tok/s` lossless greedy parity (`M = 1` vs `M = 1..4`) across:
//!   (a) Systems/Rust Code & Agent/Wayland `<tool_call>` structured workload,
//!   (b) 3-Topic Shift (`Rust Code -> Korean Analytical Prose -> Wayland GUI <tool_call>`),
//!   (c) Reference high-entropy prompt (`"Explain OS zero-copy memory paging in three concise sentences."`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use saebyeokd::{HeterogeneousInferenceEngine, InferenceTurnReport};

fn print_report(tag: &str, rep: &InferenceTurnReport) {
    let total_evals = rep.hot_expert_evals + rep.cold_expert_evals;
    let hit_pct = if total_evals > 0 {
        (rep.hot_expert_evals as f64) * 100.0 / (total_evals as f64)
    } else {
        0.0
    };
    let tps = if rep.decode_ms > 0.0 {
        (rep.generated_tokens as f64) * 1000.0 / rep.decode_ms
    } else {
        0.0
    };
    let ms_tok = if rep.generated_tokens > 0 {
        rep.decode_ms / (rep.generated_tokens as f64)
    } else {
        0.0
    };
    println!(
        "[{tag}] prompt={} gen={} prefix_hit={} prefill_ms={:.2} decode_ms={:.2} tok_s={:.2} ms_tok={:.3} gpu_hit={:.2}% (hot={} cold={}) chunks={} slots={} vram_free_mib={:.1} floor_mib={:.1} shrink={} grow={} M1={} M2={} M4={} spec_acc={}/{}",
        rep.prompt_tokens,
        rep.generated_tokens,
        rep.prefix_cache_hit_tokens,
        rep.prefill_ms,
        rep.decode_ms,
        tps,
        ms_tok,
        hit_pct,
        rep.hot_expert_evals,
        rep.cold_expert_evals,
        rep.vq_cache_active_chunks,
        rep.vq_cache_global_capacity,
        rep.vram_free_mib,
        rep.vram_floor_mib,
        rep.vram_shrink_chunks,
        rep.vram_grow_chunks,
        rep.spec_steps_m1,
        rep.spec_steps_m2,
        rep.spec_steps_m4,
        rep.spec_accepted_drafts,
        rep.spec_proposed_drafts,
    );
}

fn wait_for_file(path: &Path, timeout_sec: u64) -> Result<(), String> {
    let iters = timeout_sec * 20;
    for _ in 0..iters {
        if path.exists() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(50));
    }
    Err(format!(
        "timed out after {timeout_sec}s waiting for signal file '{}'",
        path.display()
    ))
}

fn print_phase_timings(tag: &str, engine: &HeterogeneousInferenceEngine) {
    let t = engine.last_turn_phase_timings();
    if t.steps == 0 {
        return;
    }
    let s = t.steps as f64;
    println!(
        "[{tag}_PROF] steps={} attn_router={:.2}ms pn_dtoh={:.2}ms gpu_enq={:.2}ms cpu_cold={:.2}ms commit={:.2}ms lm_head={:.2}ms promo={:.2}ms",
        t.steps,
        t.attn_router_ms / s,
        t.post_norm_dtoh_ms / s,
        t.gpu_enqueue_ms / s,
        t.cpu_cold_ms / s,
        t.commit_ms / s,
        t.lm_head_ms / s,
        t.promo_ms / s,
    );
}

fn run_parity_pair(
    engine: &mut HeterogeneousInferenceEngine,
    label: &str,
    prompt: &str,
    max_tokens: usize,
) -> Result<(), String> {
    engine.set_speculative_decoding_enabled(false);
    let rep_m1 = engine.run_prompt_turn(None, prompt, max_tokens, 0.0, false)?;
    print_report(&format!("{label}_M1"), &rep_m1);
    print_phase_timings(&format!("{label}_M1"), engine);

    engine.set_speculative_decoding_enabled(true);
    let rep_spec = engine.run_prompt_turn(None, prompt, max_tokens, 0.0, false)?;
    print_report(&format!("{label}_SPEC"), &rep_spec);
    print_phase_timings(&format!("{label}_SPEC"), engine);

    let exact = rep_m1.generated_ids == rep_spec.generated_ids;
    let preview: String = rep_spec
        .response_text
        .chars()
        .take(120)
        .map(|c| if c == '\n' { ' ' } else { c })
        .collect();
    println!(
        "[{label}_PARITY] exact_match={exact} m1_len={} spec_len={} text={preview:?}",
        rep_m1.generated_ids.len(),
        rep_spec.generated_ids.len()
    );
    if !exact {
        let first_diff = rep_m1
            .generated_ids
            .iter()
            .zip(rep_spec.generated_ids.iter())
            .position(|(a, b)| a != b);
        println!(
            "[{label}_PARITY_DIAG] first_diff={first_diff:?} m1_tok={:?} spec_tok={:?}",
            first_diff.and_then(|i| rep_m1.generated_ids.get(i)),
            first_diff.and_then(|i| rep_spec.generated_ids.get(i)),
        );
        // Re-run M1 immediately with the exact same warm cache to distinguish cache-membership
        // drift vs speculative M>1 drift.
        engine.set_speculative_decoding_enabled(false);
        let rep_m1_warm = engine.run_prompt_turn(None, prompt, max_tokens, 0.0, false)?;
        let warm_exact = rep_m1_warm.generated_ids == rep_spec.generated_ids;
        println!(
            "[{label}_PARITY_WARM_M1_VS_SPEC] exact_match={warm_exact} m1_cold_vs_warm={}",
            rep_m1.generated_ids == rep_m1_warm.generated_ids
        );
        return Err(format!("PARITY MISMATCH on {label}: first_diff={first_diff:?}"));
    }
    Ok(())
}

fn run_main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let home_default = env::var("HOME").unwrap_or_else(|_| "/opt/saebyeok".to_owned());
    let mut model_dir = PathBuf::from(format!("{home_default}/models/Qwen3.6-35B-A3B-saebyeok"));
    let mut max_seq_len: usize = 2048;
    let mut max_tokens: usize = 96;
    let mut prefer_sim = false;
    let mut enable_profile = false;
    let mut wave2_check = false;
    let mut spike_dir: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(args.get(i).ok_or("--model-dir requires value")?);
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args
                    .get(i)
                    .ok_or("--max-seq-len requires value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-seq-len: {e}"))?;
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or("--max-tokens requires value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens: {e}"))?;
            }
            "--sim" => prefer_sim = true,
            "--profile" => enable_profile = true,
            "--wave2-check" => wave2_check = true,
            "--spike-dir" => {
                i += 1;
                spike_dir = Some(PathBuf::from(args.get(i).ok_or("--spike-dir requires value")?));
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, prefer_sim, max_seq_len)?;
    engine.set_profiling_enabled(enable_profile);
    let (vtot, vfree, vfloor) = engine.query_effective_free_vram_mib();
    println!(
        "[BOOT] backend={:?} total_vram_mib={vtot:.1} free_vram_mib={vfree:.1} floor_mib={vfloor:.1} chunks={} global_slots={}",
        engine.backend_kind(),
        engine.vq_cache_active_chunks(),
        engine.vq_cache_global_capacity(),
    );

    // Optional Clause 8 external `+1.5 GiB` VRAM spike handshake:
    // 1. Write `engine_ready`, wait for `spike_phase1` (`+1,024 MiB` external CUDA alloc).
    // 2. Run live turn 1 (`0` OOM, 1-turn `cuMemFree` shrink restores free VRAM!).
    // 3. Write `spike_phase1_done`, wait for `spike_active` (`+1,536 MiB` = `+1.5 GiB` total!).
    // 4. Run live turn 2 under full `+1.5 GiB` external allocation (`0` OOM!).
    // 5. Write `spike_done`, wait for `spike_released`.
    // 6. Run post-spike recovery turns proving smooth chunk re-expansion!
    if let Some(ref sdir) = spike_dir {
        let _ = engine.run_prompt_turn(None, "Warmup steady state.", 16, 0.0, false)?;
        let (vt0, vf0, vfl0) = engine.query_effective_free_vram_mib();
        println!(
            "[SPIKE_PRE] free_mib={vf0:.1} floor_mib={vfl0:.1} total_mib={vt0:.1} chunks={}",
            engine.vq_cache_active_chunks()
        );
        fs::write(sdir.join("engine_ready"), b"1").map_err(|e| format!("write engine_ready: {e}"))?;
        wait_for_file(&sdir.join("spike_phase1"), 60)?;

        let rep_spike1 = engine.run_prompt_turn(
            None,
            "Explain OS zero-copy memory paging in three concise sentences.",
            16,
            0.0,
            false,
        )?;
        print_report("SPIKE_PHASE1_1024MIB", &rep_spike1);

        fs::write(sdir.join("spike_phase1_done"), b"1")
            .map_err(|e| format!("write spike_phase1_done: {e}"))?;
        wait_for_file(&sdir.join("spike_active"), 60)?;

        let rep_spike2 = engine.run_prompt_turn(
            None,
            "Explain OS zero-copy memory paging in three concise sentences.",
            24,
            0.0,
            false,
        )?;
        print_report("SPIKE_PHASE2_1536MIB", &rep_spike2);

        fs::write(sdir.join("spike_done"), b"1").map_err(|e| format!("write spike_done: {e}"))?;
        wait_for_file(&sdir.join("spike_released"), 60)?;

        // Run up to 8 recovery turns so +4 chunks/turn re-expands all freed chunks.
        for r in 0..8 {
            let rep_rec = engine.run_prompt_turn(None, "Recovery turn.", 8, 0.0, false)?;
            println!(
                "[SPIKE_RECOVER_{r}] free_mib={:.1} floor_mib={:.1} chunks={} grow={} shrink={}",
                rep_rec.vram_free_mib,
                rep_rec.vram_floor_mib,
                rep_rec.vq_cache_active_chunks,
                rep_rec.vram_grow_chunks,
                rep_rec.vram_shrink_chunks
            );
            if rep_rec.vram_grow_chunks == 0 && r >= 1 {
                break;
            }
        }
    }

    // Workload (a): Systems/Rust Code & Agent/Wayland `<tool_call>` structured workload.
    let prompt_a = concat!(
        "Emit ONLY the exact Rust function and Wayland `<tool_call>` lines below verbatim:\n",
        "```rust\n",
        "fn plan_vram_chunks(total_mib: f64, free_mib: f64, cur: usize) -> usize {\n",
        "    let floor = (0.12 * total_mib).max(768.0);\n",
        "    if free_mib < floor {\n",
        "        return cur.saturating_sub(((floor - free_mib) / 64.0).ceil() as usize);\n",
        "    }\n",
        "    cur + (((free_mib - floor) / 64.0).floor() as usize).min(8)\n",
        "}\n",
        "```\n",
        "<tool_call>wayland-compositor --sync-frame</tool_call>\n",
        "<tool_call>git status --short</tool_call>"
    );
    // Warm post-spike re-expanded cache to steady state on Workload (a), then measure parity & speed.
    engine.set_speculative_decoding_enabled(true);
    let _ = engine.run_prompt_turn(None, prompt_a, 128, 0.0, false)?;
    run_parity_pair(&mut engine, "WORKLOAD_A_RUST_TOOL", prompt_a, max_tokens)?;

    // Workload (b): 3-Topic Shift (Rust Code -> Korean Analytical Prose -> Wayland GUI <tool_call>).
    let prompt_b1 = "Write a concise Rust function `fn clamp_vram_floor(total_mib: f64) -> f64` that returns `max(0.12 * total_mib, 768.0)` with unit tests.";
    let prompt_b2 = "리눅스 커널의 페이지 캐시와 zero-copy DMA 경로가 고대역폭 AI 추론에서 왜 중요한지 세 문장으로 간결하게 분석하십시오.";
    let prompt_b3 = concat!(
        "Wayland desktop automation step. Emit exact tool calls matching the template:\n",
        "<tool_call>uname</tool_call>\n",
        "<tool_call>git status .</tool_call>\n",
        "Repeat those exact two `<tool_call>` lines with a one-line status summary."
    );
    run_parity_pair(&mut engine, "WORKLOAD_B1_RUST", prompt_b1, 64)?;
    run_parity_pair(&mut engine, "WORKLOAD_B2_KO_PROSE", prompt_b2, 64)?;
    run_parity_pair(&mut engine, "WORKLOAD_B3_WAYLAND_TOOL", prompt_b3, 64)?;

    // Workload (c): Reference high-entropy prompt.
    let prompt_c = "Explain OS zero-copy memory paging in three concise sentences.";
    run_parity_pair(&mut engine, "WORKLOAD_C_REF_ENTROPY", prompt_c, 64)?;

    if wave2_check {
        // Wave 2A: Prefix KV / DeltaNet multi-turn reuse (system prefix cache hit vs fresh prefill).
        engine.clear_prefix_cache();
        engine.set_speculative_decoding_enabled(true);
        let shared_sys = concat!(
            "You are SAEBYEOK OS Kernel Engineer. Always provide accurate, concise Linux systems explanations. ",
            "Key subsystems: virtual memory paging, MADV_HUGEPAGE, io_uring raw NVMe queues, DMA-BUF zero-copy scanout, ",
            "sched_ext BPF scheduling, Landlock LSM sandboxing, Btrfs atomic snapshots, PSI memory pressure control, ",
            "and heterogeneous GPU-CPU MoE slab caching with 12 percent free VRAM headroom floor. ",
            "Keep answers strictly factual, clear, and focused on kernel mechanics and memory bandwidth efficiency. ",
            "Never hallucinate syscalls or non-existent kernel flags. ",
            "Key subsystems: virtual memory paging, MADV_HUGEPAGE, io_uring raw NVMe queues, DMA-BUF zero-copy scanout, ",
            "sched_ext BPF scheduling, Landlock LSM sandboxing, Btrfs atomic snapshots, PSI memory pressure control."
        );
        let q1 = "List three Linux memory subsystems briefly.";
        let q2 = "Explain why DMA-BUF zero-copy reduces CPU overhead in two concise sentences.";
        let t1 = engine.run_prompt_turn(Some(shared_sys), q1, 32, 0.0, false)?;
        print_report("PREFIX_TURN1_MISS", &t1);
        let t2 = engine.run_prompt_turn(Some(shared_sys), q2, 48, 0.0, false)?;
        print_report("PREFIX_TURN2_HIT", &t2);
        engine.clear_prefix_cache();
        let t3 = engine.run_prompt_turn(Some(shared_sys), q2, 48, 0.0, false)?;
        print_report("PREFIX_TURN3_FRESH", &t3);
        let prefix_exact = t2.generated_ids == t3.generated_ids;
        let speedup = if t2.prefill_ms > 0.0 {
            t3.prefill_ms / t2.prefill_ms
        } else {
            0.0
        };
        println!(
            "[PREFIX_PARITY] exact_match={prefix_exact} hit_tokens={} turn2_prefill_ms={:.2} fresh_prefill_ms={:.2} speedup={:.2}x",
            t2.prefix_cache_hit_tokens, t2.prefill_ms, t3.prefill_ms, speedup
        );
        if t2.prefix_cache_hit_tokens == 0 {
            return Err("PREFIX_TURN2_HIT had prefix_cache_hit_tokens == 0".to_owned());
        }
        if !prefix_exact {
            return Err("PREFIX_PARITY mismatch between cached prefix turn and fresh prefill".to_owned());
        }

        // Wave 2B: Reclaim -> 0 VQ chunks -> clean wake -> 90+ tok/s recovery!
        let rec = engine.reclaim_memory_now()?;
        println!(
            "[WAVE2_RECLAIM] triggered={} vq_before={} vq_after={} slab={} ple_slots={} ple_bytes={} vram_free_mib={:.1}",
            rec.triggered,
            rec.vq_chunks_before,
            rec.vq_chunks_after,
            rec.slab_reclaimed,
            rec.ple_slots_after,
            rec.ple_bytes_after,
            rec.vram_free_mib
        );
        // Warm 1 turn so VQ chunks restore cleanly, then measure recovery speed on Workload A!
        let _ = engine.run_prompt_turn(None, prompt_a, 64, 0.0, false)?;
        let wake_rep = engine.run_prompt_turn(None, prompt_a, max_tokens, 0.0, false)?;
        print_report("WAVE2_POST_RECLAIM_WAKE", &wake_rep);
    }

    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("e3_general_90tps_probe error: {msg}");
            ExitCode::FAILURE
        }
    }
}
