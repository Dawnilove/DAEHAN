// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]
//! Resident `saebyeokd` inference, `27L ViT` vision, `L3` `1.58-bit` sentinel, and `PSI`/endocrine
//! daemon binary (`100%` safe Rust, `#![forbid(unsafe_code)]`, zero network sockets, `0` per-request model reload).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use saebyeok_contract::KvQuantMode;
use saebyeokd::{
    run_resident_daemon, ResidentDaemonConfig, DEFAULT_IPC_RING_PATH, DEFAULT_LM_HEAD_LORA_ENV,
    LEGACY_LM_HEAD_LORA_ENV,
};

fn print_usage() {
    println!(
        "saebyeokd v{} — HPE-BrainOS Resident Air-Gapped Compute Daemon\n\
         Usage:\n  \
           saebyeokd [--backend native] --model-dir <DIR> [--lm-head-lora <PATH>] \
           [--kv-quant <rht_int8|f32>] [--ipc-ring <PATH>] [--sensory-ring <PATH>] \
           [--multi-sensory-ring <PATH>] [--gate-sock <PATH>] [--sim] [--max-seq-len <N>] \
           [--l3-bytes <N>] [--idle-deepsleep-sec <F64>] [--scanout-active <0|1>] \
           [--vram-headroom-pct <F64>] [--idle-reclaim-secs <U64>]",
        saebyeokd::WORKSPACE_VERSION
    );
}

fn parse_args(args: &[String]) -> Result<Option<ResidentDaemonConfig>, String> {
    let env_lora = env::var(DEFAULT_LM_HEAD_LORA_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            env::var(LEGACY_LM_HEAD_LORA_ENV)
                .ok()
                .filter(|v| !v.trim().is_empty())
        });
    parse_args_with_env(args, env_lora.as_deref())
}

fn parse_args_with_env(
    args: &[String],
    env_lm_head_lora: Option<&str>,
) -> Result<Option<ResidentDaemonConfig>, String> {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(None);
    }

    let mut cfg = ResidentDaemonConfig {
        ipc_ring_path: PathBuf::from(DEFAULT_IPC_RING_PATH),
        ..ResidentDaemonConfig::default()
    };
    let mut has_model_dir = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" => {
                i += 1;
                let v = args.get(i).ok_or("--backend requires 'native'")?;
                match v.trim().to_ascii_lowercase().as_str() {
                    "native" | "saebyeok" | "daehan" => {}
                    "openai" | "external" | "ollama" => {
                        return Err(
                            "saebyeokd enforces a strict zero-socket compute air gap; run external HTTP backends in Layer-4 via 'saebyeokctl serve-openai --backend openai'".to_owned(),
                        );
                    }
                    other => {
                        return Err(format!("invalid --backend '{other}' (expected 'native')"));
                    }
                }
            }
            "--openai-endpoint" | "--openai-model" | "--openai-api-key-env" => {
                return Err(
                    "saebyeokd enforces a strict zero-socket compute air gap; --openai-* options belong exclusively to 'saebyeokctl serve-openai'".to_owned(),
                );
            }
            "--model-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--model-dir requires a directory path")?;
                cfg.model_dir = PathBuf::from(v);
                has_model_dir = true;
            }
            "--lm-head-lora" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--lm-head-lora requires a PEFT directory or .safetensors path")?;
                let trimmed = v.trim();
                if trimmed.is_empty() {
                    return Err("--lm-head-lora path cannot be empty".to_owned());
                }
                cfg.lm_head_lora_path = Some(PathBuf::from(trimmed));
            }
            "--ipc-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--ipc-ring requires a path")?;
                cfg.ipc_ring_path = PathBuf::from(v);
            }
            "--sensory-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--sensory-ring requires a path")?;
                cfg.sensory_ring_path = Some(PathBuf::from(v));
            }
            "--multi-sensory-ring" => {
                i += 1;
                let v = args.get(i).ok_or("--multi-sensory-ring requires a path")?;
                cfg.multi_sensory_ring_path = Some(PathBuf::from(v));
            }
            "--kv-quant" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--kv-quant requires 'rht_int8' or 'f32'")?;
                cfg.kv_quant_mode = KvQuantMode::parse_str(v)?;
            }
            "--gate-sock" => {
                i += 1;
                let v = args.get(i).ok_or("--gate-sock requires a socket path")?;
                cfg.gate_agent_sock = Some(PathBuf::from(v));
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
            "--l3-bytes" => {
                i += 1;
                let v = args.get(i).ok_or("--l3-bytes requires an integer")?;
                cfg.l3_bytes = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --l3-bytes '{v}': {e}"))?;
            }
            "--idle-deepsleep-sec" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--idle-deepsleep-sec requires a float value")?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --idle-deepsleep-sec '{v}': {e}"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(format!(
                        "--idle-deepsleep-sec must be finite and > 0 (got '{v}')"
                    ));
                }
                cfg.idle_deepsleep_sec = parsed;
            }
            "--scanout-active" => {
                i += 1;
                let v = args.get(i).ok_or("--scanout-active requires 0 or 1")?;
                cfg.scanout_active = match v.as_str() {
                    "0" | "false" => false,
                    "1" | "true" => true,
                    _ => return Err(format!("invalid --scanout-active '{v}' (expected 0 or 1)")),
                };
            }
            "--vram-headroom-pct" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--vram-headroom-pct requires a float value (>= 12.0)")?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --vram-headroom-pct '{v}': {e}"))?;
                if !parsed.is_finite() {
                    return Err(format!("--vram-headroom-pct must be finite (got '{v}')"));
                }
                cfg.vram_headroom_pct = parsed.clamp(12.0, 90.0);
            }
            "--idle-reclaim-secs" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--idle-reclaim-secs requires a u64 seconds value")?;
                cfg.idle_reclaim_secs = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --idle-reclaim-secs '{v}': {e}"))?;
            }
            other => return Err(format!("unknown saebyeokd option '{other}'")),
        }
        i += 1;
    }

    if cfg.lm_head_lora_path.is_none() {
        if let Some(env_val) = env_lm_head_lora {
            let trimmed = env_val.trim();
            if !trimmed.is_empty() {
                cfg.lm_head_lora_path = Some(PathBuf::from(trimmed));
            }
        }
    }

    if !has_model_dir {
        return Err("--model-dir <DIR> is required for air-gapped saebyeokd".to_owned());
    }
    Ok(Some(cfg))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = match parse_args(&args) {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("saebyeokd error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "saebyeokd v{} starting (backend=native, model_dir={}, lm_head_lora={}, ipc_ring={}, gate_sock={}, sim={}, max_seq_len={}, l3_bytes={}, vram_headroom_pct={:.1}, idle_reclaim_secs={})",
        saebyeokd::WORKSPACE_VERSION,
        cfg.model_dir.display(),
        cfg.lm_head_lora_path
            .as_ref()
            .map_or_else(|| "none".to_owned(), |p| p.display().to_string()),
        cfg.ipc_ring_path.display(),
        cfg.gate_agent_sock
            .as_ref()
            .map_or_else(|| "none".to_owned(), |p| p.display().to_string()),
        cfg.prefer_sim,
        cfg.max_seq_len,
        cfg.l3_bytes,
        cfg.vram_headroom_pct,
        cfg.idle_reclaim_secs,
    );

    match run_resident_daemon(&cfg) {
        Ok(summary) => {
            println!(
                "saebyeokd clean shutdown (uptime_ms={}, requests={}, hot_evals={}, cold_evals={}, sentinel_suppressed={}, sentinel_wakeups={}, vision_loaded={}, sensory_killed={}, sleep_epoch={}, sleep_slots={}, sleep_hits={}, gate_actions={}, gate_rollbacks={}, gate_challenges={})",
                summary.uptime_ms,
                summary.requests_served,
                summary.hot_expert_evals,
                summary.cold_expert_evals,
                summary.sentinel_suppressed_frames,
                summary.sentinel_wakeup_frames,
                summary.vision_loaded,
                summary.sensory_killed,
                summary.sleep_epoch,
                summary.sleep_active_slots,
                summary.sleep_hits,
                summary.gate_actions_dispatched,
                summary.gate_rollbacks_triggered,
                summary.gate_challenges_issued,
            );
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("saebyeokd fatal: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_supports_lm_head_lora_cli_and_env_fallback() {
        let base = vec!["--model-dir".to_owned(), "/models/qwen4".to_owned()];
        let cfg_none = parse_args_with_env(&base, None)
            .expect("valid base args")
            .expect("some config");
        assert!(cfg_none.lm_head_lora_path.is_none());

        let cfg_env = parse_args_with_env(&base, Some("/adapters/ko-lora"))
            .expect("valid env fallback")
            .expect("some config");
        assert_eq!(
            cfg_env.lm_head_lora_path,
            Some(PathBuf::from("/adapters/ko-lora"))
        );

        let with_cli = vec![
            "--model-dir".to_owned(),
            "/models/qwen4".to_owned(),
            "--lm-head-lora".to_owned(),
            "/adapters/cli-lora".to_owned(),
        ];
        let cfg_cli = parse_args_with_env(&with_cli, Some("/adapters/env-lora"))
            .expect("cli overrides env")
            .expect("some config");
        assert_eq!(
            cfg_cli.lm_head_lora_path,
            Some(PathBuf::from("/adapters/cli-lora"))
        );

        let empty_cli = vec![
            "--model-dir".to_owned(),
            "/models/qwen4".to_owned(),
            "--lm-head-lora".to_owned(),
            "   ".to_owned(),
        ];
        assert!(parse_args_with_env(&empty_cli, None).is_err());

        let nan_sleep = vec![
            "--model-dir".to_owned(),
            "/models/qwen4".to_owned(),
            "--idle-deepsleep-sec".to_owned(),
            "NaN".to_owned(),
        ];
        assert!(parse_args_with_env(&nan_sleep, None).is_err());

        let kv_f32 = vec![
            "--model-dir".to_owned(),
            "/models/qwen4".to_owned(),
            "--kv-quant".to_owned(),
            "f32".to_owned(),
        ];
        let cfg_kv = parse_args_with_env(&kv_f32, None)
            .expect("valid kv-quant")
            .expect("some config");
        assert_eq!(cfg_kv.kv_quant_mode, KvQuantMode::F32);

        let forbidden_openai = vec!["--backend".to_owned(), "openai".to_owned()];
        let err = parse_args_with_env(&forbidden_openai, None)
            .expect_err("saebyeokd must reject --backend openai fail-closed");
        assert!(err.contains("zero-socket compute air gap"));
    }
}
