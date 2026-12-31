// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe, idempotent agent-CLI configuration connector (`saebyeokctl connect`) for
//! `Orca` (`ACP v1`), `Antigravity`, `Claude Code`, `Codex CLI`, `OpenCode2`, and `Herdr`
//! (`0` external crates, `#![forbid(unsafe_code)]`, `0` shell).
//!
//! - Defaults strictly to `--dry-run` (`0` disk mutations).
//! - `--apply` follows symlinks without breaking link targets, verifies pre-rename SHA-256 against
//!   concurrent edits, preserves original `.bak` backups (`0600`) without clobbering, and persists
//!   via `fsync` + atomic `rename` + `sync_dir`.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use saebyeok_gate::crypto::sha256;
use saebyeok_gate::sync_dir;

pub use crate::connect_targets::{ConnectOptions, ConnectTarget, DEFAULT_MODEL_NAME};
use crate::connect_targets::{
    merge_codex_toml, merge_mcp_json_config, merge_opencode2_json_config, merge_orca_settings_json,
    render_herdr_manifest_toml,
};
use crate::mcp_server::{LocalBridgeClient, DEFAULT_BRIDGE_URL};
use crate::openai_wire::BRAND_DISPLAY_NAME;
use crate::token_store::now_unix_secs;

/// Backward-compatible CLI flag alias accepted alongside `--saebyeokctl-bin`.
pub const LEGACY_CLI_BIN_FLAG: &str = "--daehanctl-bin";

static CONNECT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct ExistingConfigSnapshot {
    resolved_path: PathBuf,
    content: Option<String>,
    sha256_digest: Option<[u8; 32]>,
    mode: u32,
}

fn backup_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".bak");
    PathBuf::from(os)
}

fn timestamped_backup_path_for(path: &Path) -> PathBuf {
    let seq = CONNECT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".{}.{seq}.bak", now_unix_secs()));
    PathBuf::from(os)
}

fn read_existing_config_once(path: &Path) -> Result<ExistingConfigSnapshot, String> {
    match fs::symlink_metadata(path) {
        Ok(_) => {
            let resolved_path = fs::canonicalize(path)
                .map_err(|e| format!("failed to resolve '{}': {e}", path.display()))?;
            let meta = fs::metadata(&resolved_path)
                .map_err(|e| format!("failed to stat '{}': {e}", resolved_path.display()))?;
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt;
                let m = meta.permissions().mode() & 0o777;
                if m == 0 { 0o600 } else { m }
            };
            #[cfg(not(unix))]
            let mode = {
                let _ = meta;
                0o600u32
            };
            let content = fs::read_to_string(&resolved_path)
                .map_err(|e| format!("failed to read '{}': {e}", resolved_path.display()))?;
            let digest = sha256(content.as_bytes());
            Ok(ExistingConfigSnapshot {
                resolved_path,
                content: Some(content),
                sha256_digest: Some(digest),
                mode,
            })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ExistingConfigSnapshot {
            resolved_path: path.to_path_buf(),
            content: None,
            sha256_digest: None,
            mode: 0o600,
        }),
        Err(e) => Err(format!("failed to stat '{}': {e}", path.display())),
    }
}

fn create_new_synced_file(path: &Path, bytes: &[u8], mode: u32) -> Result<(), String> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;

    let mut f = opts
        .open(path)
        .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
    if let Err(e) = f.write_all(bytes).and_then(|()| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(path);
        return Err(format!("failed to write/fsync '{}': {e}", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
    Ok(())
}

fn verify_no_concurrent_edit(snap: &ExistingConfigSnapshot) -> Result<(), String> {
    match (&snap.sha256_digest, fs::read(&snap.resolved_path)) {
        (Some(expected), Ok(cur_bytes)) => {
            if &sha256(&cur_bytes) != expected {
                return Err(format!(
                    "concurrent modification detected on '{}' before atomic replace; aborting",
                    snap.resolved_path.display()
                ));
            }
            Ok(())
        }
        (Some(_), Err(e)) => Err(format!(
            "target '{}' disappeared during merge: {e}",
            snap.resolved_path.display()
        )),
        (None, Ok(_)) => Err(format!(
            "target '{}' was concurrently created during merge; aborting",
            snap.resolved_path.display()
        )),
        (None, Err(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        (None, Err(e)) => Err(format!(
            "failed to re-stat '{}': {e}",
            snap.resolved_path.display()
        )),
    }
}

fn write_file_atomic_with_backup(
    snap: &ExistingConfigSnapshot,
    new_content: &str,
) -> Result<(bool, Option<PathBuf>), String> {
    let path = &snap.resolved_path;
    if snap.content.as_deref() == Some(new_content) {
        return Ok((false, None));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }

    verify_no_concurrent_edit(snap)?;

    let mut created_bak = None;
    if let Some(ref prev) = snap.content {
        let primary_bak = backup_path_for(path);
        let bak_target = if fs::symlink_metadata(&primary_bak).is_err() {
            primary_bak
        } else {
            timestamped_backup_path_for(path)
        };
        // Backups strictly use 0600 so user configs/keys are never world-readable.
        create_new_synced_file(&bak_target, prev.as_bytes(), 0o600)?;
        created_bak = Some(bak_target);
    }

    let parent_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let base_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let mut tmp_path_opt = None;
    for _ in 0..16 {
        let seq = CONNECT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent_dir.join(format!(
            ".{base_name}.saebyeok_tmp_{}_{seq}",
            std::process::id()
        ));
        match create_new_synced_file(&candidate, new_content.as_bytes(), snap.mode) {
            Ok(()) => {
                tmp_path_opt = Some(candidate);
                break;
            }
            Err(_) if candidate.exists() => continue,
            Err(e) => return Err(e),
        }
    }
    let tmp_path = tmp_path_opt
        .ok_or_else(|| format!("failed to allocate unique temp file for '{}'", path.display()))?;

    if let Err(e) = verify_no_concurrent_edit(snap) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to atomically replace '{}': {e}",
            path.display()
        ));
    }
    let _ = sync_dir(parent_dir);
    Ok((true, created_bak))
}

fn process_target_file(
    label: &str,
    snap: &ExistingConfigSnapshot,
    new_content: &str,
    apply: bool,
) -> Result<(), String> {
    if !apply {
        println!("[dry-run] {label}: {}", snap.resolved_path.display());
        println!("{new_content}");
        return Ok(());
    }
    let (changed, bak) = write_file_atomic_with_backup(snap, new_content)?;
    if changed {
        if let Some(b) = bak {
            println!(
                "[applied] {label}: updated {} (backup: {})",
                snap.resolved_path.display(),
                b.display()
            );
        } else {
            println!(
                "[applied] {label}: created {}",
                snap.resolved_path.display()
            );
        }
    } else {
        println!(
            "[applied] {label}: unchanged (idempotent) {}",
            snap.resolved_path.display()
        );
    }
    Ok(())
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_binary_in_path(bin_name: &str) -> Option<PathBuf> {
    let p = Path::new(bin_name);
    if p.components().count() > 1 {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(bin_name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn verify_executable_saebyeokctl_for_orca(bin_spec: &str) -> Result<String, String> {
    let candidate = Path::new(bin_spec);
    let resolved = if candidate.components().count() > 1 {
        if !is_executable_file(candidate) {
            return Err(format!(
                "saebyeokctl binary '{}' does not exist or is not executable (refusing to write broken agentCmdOverrides.opencode2)",
                candidate.display()
            ));
        }
        fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf())
    } else {
        find_binary_in_path(bin_spec).ok_or_else(|| {
            format!(
                "saebyeokctl binary '{bin_spec}' not found in PATH; pass --saebyeokctl-bin <ABSOLUTE_PATH>"
            )
        })?
    };
    resolved
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| "resolved saebyeokctl binary path is not valid UTF-8".to_owned())
}

fn report_cli_readiness(cli_bin: &str) {
    if find_binary_in_path(cli_bin).is_none() {
        println!(
            "  [status] configured_but_not_runnable ('{cli_bin}' binary not currently found in PATH)"
        );
    }
}

/// Executes `saebyeokctl connect` across the selected targets.
pub fn run_connect(opts: &ConnectOptions) -> Result<(), String> {
    let _ = LocalBridgeClient::from_url(&opts.endpoint)?;
    if let Some(ref host) = opts.ssh_host {
        if host.trim().is_empty() || host.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err("--ssh-host must be a non-empty host alias without spaces".to_owned());
        }
    }

    let targets: &[ConnectTarget] = match opts.target {
        ConnectTarget::Antigravity => &[ConnectTarget::Antigravity],
        ConnectTarget::ClaudeCode => &[ConnectTarget::ClaudeCode],
        ConnectTarget::Codex => &[ConnectTarget::Codex],
        ConnectTarget::OpenCode2 => &[ConnectTarget::OpenCode2],
        ConnectTarget::Orca => &[ConnectTarget::Orca],
        ConnectTarget::Herdr => &[ConnectTarget::Herdr],
        ConnectTarget::All => &[
            ConnectTarget::Antigravity,
            ConnectTarget::ClaudeCode,
            ConnectTarget::Codex,
            ConnectTarget::OpenCode2,
        ],
    };

    for &t in targets {
        match t {
            ConnectTarget::Antigravity => {
                let path = opts
                    .home_dir
                    .join(".gemini")
                    .join("antigravity")
                    .join("mcp_config.json");
                let snap = read_existing_config_once(&path)?;
                let merged = merge_mcp_json_config(snap.content.as_deref(), opts)?;
                process_target_file("antigravity", &snap, &merged, opts.apply)?;
                if let Some(ref ws) = opts.workspace_dir {
                    let ws_path = ws.join(".agents").join("mcp_config.json");
                    let ws_snap = read_existing_config_once(&ws_path)?;
                    let ws_merged = merge_mcp_json_config(ws_snap.content.as_deref(), opts)?;
                    process_target_file("antigravity-workspace", &ws_snap, &ws_merged, opts.apply)?;
                }
            }
            ConnectTarget::ClaudeCode => {
                let path = opts.home_dir.join(".claude.json");
                let snap = read_existing_config_once(&path)?;
                let merged = merge_mcp_json_config(snap.content.as_deref(), opts)?;
                process_target_file("claude-code", &snap, &merged, opts.apply)?;
                println!(
                    "  [claude-code run] ANTHROPIC_BASE_URL={} ANTHROPIC_API_KEY=\"$ANTHROPIC_API_KEY\" claude --model {}",
                    opts.endpoint, opts.model
                );
                report_cli_readiness("claude");
            }
            ConnectTarget::Codex => {
                let path = opts.home_dir.join(".codex").join("config.toml");
                let snap = read_existing_config_once(&path)?;
                let merged = merge_codex_toml(snap.content.as_deref(), opts)?;
                process_target_file("codex", &snap, &merged, opts.apply)?;
                println!(
                    "  [codex run] SAEBYEOK_API_KEY=\"$SAEBYEOK_API_KEY\" codex --profile saebyeok"
                );
                report_cli_readiness("codex");
            }
            ConnectTarget::OpenCode2 => {
                let path = opts
                    .home_dir
                    .join(".config")
                    .join("opencode")
                    .join("opencode.json");
                let snap = read_existing_config_once(&path)?;
                let merged = merge_opencode2_json_config(snap.content.as_deref(), opts)?;
                process_target_file("opencode2", &snap, &merged, opts.apply)?;
                if let Some(ref ws) = opts.workspace_dir {
                    let ws_path = ws.join("opencode.json");
                    let ws_snap = read_existing_config_once(&ws_path)?;
                    let ws_merged = merge_opencode2_json_config(ws_snap.content.as_deref(), opts)?;
                    process_target_file("opencode2-workspace", &ws_snap, &ws_merged, opts.apply)?;
                }
                println!(
                    "  [opencode2 run] SAEBYEOK_API_KEY=\"$SAEBYEOK_API_KEY\" opencode --model saebyeok/{}",
                    opts.model
                );
                report_cli_readiness("opencode");
            }
            ConnectTarget::Orca => {
                let mut effective_opts = opts.clone();
                if opts.apply {
                    effective_opts.saebyeokctl_bin =
                        verify_executable_saebyeokctl_for_orca(&opts.saebyeokctl_bin)?;
                }
                let orca_path = opts.orca_config_path.clone().unwrap_or_else(|| {
                    opts.home_dir
                        .join(".config")
                        .join("orca")
                        .join("settings.json")
                });
                let snap = read_existing_config_once(&orca_path)?;
                let merged = merge_orca_settings_json(snap.content.as_deref(), &effective_opts)?;
                process_target_file("orca", &snap, &merged, opts.apply)?;

                if let Some(ref ws) = opts.workspace_dir {
                    let ws_path = ws.join("opencode.json");
                    let ws_snap = read_existing_config_once(&ws_path)?;
                    let ws_merged =
                        merge_opencode2_json_config(ws_snap.content.as_deref(), &effective_opts)?;
                    process_target_file("orca-workspace", &ws_snap, &ws_merged, opts.apply)?;
                }
                println!(
                    "  [orca acp] Model: {BRAND_DISPLAY_NAME} ({}) via native ACP v1 (`saebyeokctl acp`)",
                    effective_opts.model
                );
                println!(
                    "  [orca token] Save 0600 Bearer token at ~/.local/state/saebyeok/acp_token or export SAEBYEOK_API_KEY"
                );
            }
            ConnectTarget::Herdr => {
                let path = opts
                    .home_dir
                    .join(".config")
                    .join("herdr")
                    .join("agent-detection")
                    .join("saebyeok.toml");
                let snap = read_existing_config_once(&path)?;
                let rendered = render_herdr_manifest_toml(opts);
                process_target_file("herdr", &snap, &rendered, opts.apply)?;
                report_cli_readiness("herdr");
            }
            ConnectTarget::All => {}
        }
    }
    Ok(())
}

/// Entrypoint for `saebyeokctl connect <orca|antigravity|claude-code|codex|opencode2|herdr|all> ...`.
pub fn cmd_connect(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        println!(
            "Usage: saebyeokctl connect <orca|antigravity|claude-code|codex|opencode2|herdr|all> \
             [--dry-run | --apply] [--endpoint {DEFAULT_BRIDGE_URL}] [--model {DEFAULT_MODEL_NAME}] \
             [--saebyeokctl-bin <PATH>] [--ssh-host <HOST>] [--home-dir <DIR>] \
             [--workspace <DIR>] [--orca-config <PATH>]"
        );
        return Ok(());
    }

    let target = match args[0].as_str() {
        "antigravity" => ConnectTarget::Antigravity,
        "claude-code" => ConnectTarget::ClaudeCode,
        "codex" => ConnectTarget::Codex,
        "opencode2" | "opencode" => ConnectTarget::OpenCode2,
        "orca" => ConnectTarget::Orca,
        "herdr" => ConnectTarget::Herdr,
        "all" => ConnectTarget::All,
        other => {
            return Err(format!(
                "unknown connect target '{other}' (expected orca|antigravity|claude-code|codex|opencode2|herdr|all)"
            ));
        }
    };

    let mut apply = false;
    let mut saw_dry_run = false;
    let mut saw_apply = false;
    let mut endpoint = DEFAULT_BRIDGE_URL.to_owned();
    let mut model = DEFAULT_MODEL_NAME.to_owned();
    let mut saebyeokctl_bin: Option<String> = None;
    let mut ssh_host: Option<String> = None;
    let mut home_dir: Option<PathBuf> = None;
    let mut workspace_dir: Option<PathBuf> = None;
    let mut orca_config_path: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dry-run" => {
                saw_dry_run = true;
                apply = false;
            }
            "--apply" => {
                saw_apply = true;
                apply = true;
            }
            "--endpoint" => {
                i += 1;
                endpoint = args
                    .get(i)
                    .ok_or("--endpoint requires an http://127.0.0.1:<port> URL")?
                    .trim_end_matches('/')
                    .to_owned();
            }
            "--model" => {
                i += 1;
                model = args
                    .get(i)
                    .ok_or("--model requires a model name")?
                    .clone();
            }
            "--saebyeokctl-bin" | LEGACY_CLI_BIN_FLAG => {
                i += 1;
                saebyeokctl_bin = Some(
                    args.get(i)
                        .ok_or("--saebyeokctl-bin requires a binary path")?
                        .clone(),
                );
            }
            "--ssh-host" => {
                i += 1;
                ssh_host = Some(
                    args.get(i)
                        .ok_or("--ssh-host requires an SSH host alias")?
                        .clone(),
                );
            }
            "--home-dir" => {
                i += 1;
                home_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--home-dir requires a directory path")?,
                ));
            }
            "--workspace" => {
                i += 1;
                workspace_dir = Some(PathBuf::from(
                    args.get(i)
                        .ok_or("--workspace requires a workspace directory path")?,
                ));
            }
            "--orca-config" => {
                i += 1;
                orca_config_path = Some(PathBuf::from(
                    args.get(i)
                        .ok_or("--orca-config requires an Orca settings.json path")?,
                ));
            }
            other => return Err(format!("unknown connect option '{other}'")),
        }
        i += 1;
    }

    if saw_dry_run && saw_apply {
        return Err("specify at most one of --dry-run or --apply".to_owned());
    }

    let resolved_home = match home_dir {
        Some(h) => h,
        None => env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .ok_or_else(|| "could not resolve home directory; pass --home-dir <DIR>".to_owned())?,
    };

    let resolved_bin = saebyeokctl_bin.unwrap_or_else(|| {
        env::current_exe()
            .ok()
            .and_then(|p| p.to_str().map(str::to_owned))
            .unwrap_or_else(|| "saebyeokctl".to_owned())
    });

    let opts = ConnectOptions {
        target,
        apply,
        endpoint,
        model,
        saebyeokctl_bin: resolved_bin,
        ssh_host,
        home_dir: resolved_home,
        workspace_dir,
        orca_config_path,
    };
    run_connect(&opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_core::{parse_json, JsonValue};

    #[test]
    fn connect_orca_dry_run_and_apply_validates_executable_and_preserves_original_backup() {
        let tmp_dir = env::temp_dir().join(format!("saebyeokctl_orca_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let orca_cfg = tmp_dir.join("settings.json");
        let orig = "{\n  \"uiScale\": 1,\n  \"agentCmdOverrides\": {\n    \"claude\": \"/bin/true\"\n  }\n}\n";
        fs::write(&orca_cfg, orig).unwrap();

        // Missing binary MUST fail-closed on --apply
        let bad_opts = ConnectOptions {
            target: ConnectTarget::Orca,
            apply: true,
            endpoint: DEFAULT_BRIDGE_URL.to_owned(),
            model: DEFAULT_MODEL_NAME.to_owned(),
            saebyeokctl_bin: tmp_dir
                .join("nonexistent_saebyeokctl")
                .to_str()
                .unwrap()
                .to_owned(),
            ssh_host: None,
            home_dir: tmp_dir.clone(),
            workspace_dir: None,
            orca_config_path: Some(orca_cfg.clone()),
        };
        assert!(run_connect(&bad_opts).is_err());
        assert_eq!(fs::read_to_string(&orca_cfg).unwrap(), orig);

        // Create a real executable dummy binary inside tmp_dir
        let fake_bin = tmp_dir.join("saebyeokctl_exec");
        fs::write(&fake_bin, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let ok_opts = ConnectOptions {
            saebyeokctl_bin: fake_bin.to_str().unwrap().to_owned(),
            ..bad_opts
        };
        run_connect(&ok_opts).expect("orca apply 1");

        let merged_str = fs::read_to_string(&orca_cfg).unwrap();
        let parsed = parse_json(&merged_str).unwrap();
        assert_eq!(parsed.get("uiScale").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(
            parsed
                .get("agentCmdOverrides")
                .and_then(|o| o.get("claude"))
                .and_then(JsonValue::as_str),
            Some("/bin/true")
        );
        assert!(
            parsed
                .get("agentCmdOverrides")
                .and_then(|o| o.get("opencode2"))
                .and_then(JsonValue::as_str)
                .unwrap()
                .ends_with("saebyeokctl_exec")
        );

        let primary_bak = tmp_dir.join("settings.json.bak");
        assert_eq!(fs::read_to_string(&primary_bak).unwrap(), orig);

        // Simulate user manually editing settings.json again, then re-applying -> primary .bak MUST stay untouched!
        fs::write(&orca_cfg, "{\n  \"uiScale\": 2\n}\n").unwrap();
        run_connect(&ok_opts).expect("orca apply 2 after manual edit");
        assert_eq!(
            fs::read_to_string(&primary_bak).unwrap(),
            orig,
            "original .bak must never be overwritten"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
