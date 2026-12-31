// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Target configuration builders and JSON/TOML mergers for `saebyeokctl connect`
//! (`Antigravity`, `Claude Code`, `Codex`, `OpenCode2`, `Orca`, `Herdr`; `0` external crates,
//! `#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use saebyeok_core::{json_escape_str, parse_json, JsonValue};

use crate::openai_wire::{BRAND_DISPLAY_NAME, DEFAULT_RESIDENT_MODEL_ID};

/// Default model identifier configured across agent connectors (`"daehan-saebyeok"`).
pub const DEFAULT_MODEL_NAME: &str = DEFAULT_RESIDENT_MODEL_ID;
pub(crate) const TOML_BEGIN_MARKER: &str = "# BEGIN SAEBYEOK MANAGED";
pub(crate) const TOML_END_MARKER: &str = "# END SAEBYEOK MANAGED";

/// Supported external coding-agent targets for `saebyeokctl connect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectTarget {
    Antigravity,
    ClaudeCode,
    Codex,
    OpenCode2,
    Orca,
    Herdr,
    All,
}

/// Validated invocation options for `saebyeokctl connect`.
#[derive(Debug, Clone)]
pub struct ConnectOptions {
    pub target: ConnectTarget,
    pub apply: bool,
    pub endpoint: String,
    pub model: String,
    pub saebyeokctl_bin: String,
    pub ssh_host: Option<String>,
    pub home_dir: PathBuf,
    pub workspace_dir: Option<PathBuf>,
    pub orca_config_path: Option<PathBuf>,
}

/// Pretty-formats a `JsonValue` with 2-space indentation, explicitly covering `JsonValue::Uint`.
#[must_use]
pub fn format_json_pretty(val: &JsonValue, indent: usize) -> String {
    let mut out = String::new();
    write_json_pretty(val, indent, &mut out);
    out
}

fn write_json_pretty(val: &JsonValue, indent: usize, out: &mut String) {
    use std::fmt::Write as _;
    match val {
        JsonValue::Null
        | JsonValue::Bool(_)
        | JsonValue::Int(_)
        | JsonValue::Uint(_)
        | JsonValue::Float(_)
        | JsonValue::String(_) => {
            val.write_json_into(out);
        }
        JsonValue::Array(arr) => {
            if arr.is_empty() {
                out.push_str("[]");
                return;
            }
            let all_scalars = arr
                .iter()
                .all(|v| !matches!(v, JsonValue::Array(_) | JsonValue::Object(_)));
            if all_scalars && arr.len() <= 8 {
                out.push('[');
                for (idx, item) in arr.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    item.write_json_into(out);
                }
                out.push(']');
                return;
            }
            out.push_str("[\n");
            let child_indent = indent + 2;
            for (idx, item) in arr.iter().enumerate() {
                for _ in 0..child_indent {
                    out.push(' ');
                }
                write_json_pretty(item, child_indent, out);
                if idx + 1 < arr.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            let child_indent = indent + 2;
            let len = map.len();
            for (idx, (k, v)) in map.iter().enumerate() {
                for _ in 0..child_indent {
                    out.push(' ');
                }
                let _ = write!(out, "{}: ", json_escape_str(k));
                write_json_pretty(v, child_indent, out);
                if idx + 1 < len {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
    }
}

/// Scans outside JSON string literals and rejects JSONC (`//` or `/* ... */`) comments so automatic
/// config rewrites never strip or corrupt user comments.
pub fn reject_jsonc_comments(raw: &str) -> Result<(), String> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') {
            return Err(
                "JSONC comments ('//' or '/* */') detected in existing config; refusing automatic rewrite to preserve user comments"
                    .to_owned(),
            );
        }
        i += 1;
    }
    Ok(())
}

fn parse_existing_json_object(
    existing_text: Option<&str>,
    label: &str,
) -> Result<BTreeMap<String, JsonValue>, String> {
    match existing_text {
        Some(raw) if !raw.trim().is_empty() => {
            reject_jsonc_comments(raw)?;
            match parse_json(raw) {
                Ok(JsonValue::Object(map)) => Ok(map),
                Ok(_) => Err(format!("existing {label} root must be a JSON object")),
                Err(e) => Err(format!("existing {label} is invalid JSON: {e}")),
            }
        }
        _ => Ok(BTreeMap::new()),
    }
}

pub(crate) fn mcp_command_and_args(opts: &ConnectOptions) -> (String, Vec<String>) {
    if let Some(ref host) = opts.ssh_host {
        (
            "ssh".to_owned(),
            vec![
                "-o".to_owned(),
                "BatchMode=yes".to_owned(),
                host.clone(),
                "~/.local/bin/saebyeokctl".to_owned(),
                "mcp-serve".to_owned(),
                "--bridge-url".to_owned(),
                opts.endpoint.clone(),
            ],
        )
    } else {
        (
            opts.saebyeokctl_bin.clone(),
            vec![
                "mcp-serve".to_owned(),
                "--bridge-url".to_owned(),
                opts.endpoint.clone(),
            ],
        )
    }
}

fn build_mcp_server_entry(opts: &ConnectOptions) -> JsonValue {
    let (cmd, args) = mcp_command_and_args(opts);
    let mut entry = BTreeMap::new();
    entry.insert("command".to_owned(), JsonValue::String(cmd));
    entry.insert(
        "args".to_owned(),
        JsonValue::Array(args.into_iter().map(JsonValue::String).collect()),
    );
    JsonValue::Object(entry)
}

/// Merges the `saebyeok` MCP stdio server entry into Antigravity / Claude Code JSON configs.
pub fn merge_mcp_json_config(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let mut root_map = parse_existing_json_object(existing_text, "MCP JSON config")?;

    let mut servers_map = match root_map.remove("mcpServers") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => {
            return Err("existing JSON config field 'mcpServers' is not a JSON object".to_owned());
        }
        None => BTreeMap::new(),
    };

    servers_map.insert("saebyeok".to_owned(), build_mcp_server_entry(opts));
    root_map.insert("mcpServers".to_owned(), JsonValue::Object(servers_map));

    let mut out = format_json_pretty(&JsonValue::Object(root_map), 0);
    out.push('\n');
    Ok(out)
}

fn build_opencode2_saebyeok_provider(
    opts: &ConnectOptions,
    existing_provider: Option<JsonValue>,
) -> Result<JsonValue, String> {
    let mut prov_map = match existing_provider {
        Some(JsonValue::Object(m)) => m,
        Some(_) => {
            return Err(
                "existing opencode.json 'provider.saebyeok' is not a JSON object".to_owned(),
            );
        }
        None => BTreeMap::new(),
    };

    prov_map.insert(
        "npm".to_owned(),
        JsonValue::String("@ai-sdk/openai-compatible".to_owned()),
    );
    prov_map.insert(
        "name".to_owned(),
        JsonValue::String(BRAND_DISPLAY_NAME.to_owned()),
    );

    let mut options_map = match prov_map.remove("options") {
        Some(JsonValue::Object(m)) => m,
        _ => BTreeMap::new(),
    };
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    options_map.insert("baseURL".to_owned(), JsonValue::String(base_url));
    options_map
        .entry("apiKey".to_owned())
        .or_insert_with(|| JsonValue::String("{env:SAEBYEOK_API_KEY}".to_owned()));
    prov_map.insert("options".to_owned(), JsonValue::Object(options_map));

    let mut models_map = match prov_map.remove("models") {
        Some(JsonValue::Object(m)) => m,
        _ => BTreeMap::new(),
    };
    let mut model_entry = BTreeMap::new();
    let display_title = if opts.model == DEFAULT_RESIDENT_MODEL_ID {
        BRAND_DISPLAY_NAME.to_owned()
    } else {
        format!("{BRAND_DISPLAY_NAME} · {}", opts.model)
    };
    model_entry.insert("name".to_owned(), JsonValue::String(display_title));
    model_entry.insert("reasoning".to_owned(), JsonValue::Bool(true));
    model_entry.insert("tool_call".to_owned(), JsonValue::Bool(true));
    model_entry.insert("attachment".to_owned(), JsonValue::Bool(true));

    let mut effort_map = BTreeMap::new();
    effort_map.insert(
        "effort".to_owned(),
        JsonValue::Array(vec![
            JsonValue::String("low".to_owned()),
            JsonValue::String("medium".to_owned()),
            JsonValue::String("high".to_owned()),
        ]),
    );
    let mut caps_map = BTreeMap::new();
    caps_map.insert("reasoning".to_owned(), JsonValue::Object(effort_map));
    model_entry.insert("capabilities".to_owned(), JsonValue::Object(caps_map));

    models_map.insert(opts.model.clone(), JsonValue::Object(model_entry));
    prov_map.insert("models".to_owned(), JsonValue::Object(models_map));

    Ok(JsonValue::Object(prov_map))
}

/// Merges the `saebyeok` local provider into `opencode.json`.
pub fn merge_opencode2_json_config(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let mut root_map = parse_existing_json_object(existing_text, "opencode.json")?;

    root_map
        .entry("$schema".to_owned())
        .or_insert_with(|| JsonValue::String("https://opencode.ai/config.json".to_owned()));

    let mut provider_map = match root_map.remove("provider") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => {
            return Err("existing opencode.json field 'provider' is not a JSON object".to_owned());
        }
        None => BTreeMap::new(),
    };

    let prev_saebyeok = provider_map.remove("saebyeok");
    let merged_saebyeok = build_opencode2_saebyeok_provider(opts, prev_saebyeok)?;
    provider_map.insert("saebyeok".to_owned(), merged_saebyeok);
    root_map.insert("provider".to_owned(), JsonValue::Object(provider_map));

    let mut out = format_json_pretty(&JsonValue::Object(root_map), 0);
    out.push('\n');
    Ok(out)
}

/// Merges `agentCmdOverrides.opencode2 = "<saebyeokctl_bin>"` into Orca `settings.json` while
/// preserving every existing key and sibling `agentCmdOverrides` entry.
pub fn merge_orca_settings_json(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let mut root_map = parse_existing_json_object(existing_text, "Orca settings.json")?;

    let mut overrides_map = match root_map.remove("agentCmdOverrides") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => {
            return Err(
                "existing Orca settings.json field 'agentCmdOverrides' is not a JSON object"
                    .to_owned(),
            );
        }
        None => BTreeMap::new(),
    };

    overrides_map.insert(
        "opencode2".to_owned(),
        JsonValue::String(opts.saebyeokctl_bin.clone()),
    );
    root_map.insert(
        "agentCmdOverrides".to_owned(),
        JsonValue::Object(overrides_map),
    );

    let mut out = format_json_pretty(&JsonValue::Object(root_map), 0);
    out.push('\n');
    Ok(out)
}

fn render_codex_managed_block(opts: &ConnectOptions) -> String {
    let (cmd, args) = mcp_command_and_args(opts);
    let args_toml = args
        .iter()
        .map(|a| json_escape_str(a))
        .collect::<Vec<_>>()
        .join(", ");
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    format!(
        "{TOML_BEGIN_MARKER}\n\
         [model_providers.saebyeok]\n\
         name = {}\n\
         base_url = {}\n\
         wire_api = \"responses\"\n\
         env_key = \"SAEBYEOK_API_KEY\"\n\
         \n\
         [profiles.saebyeok]\n\
         model_provider = \"saebyeok\"\n\
         model = {}\n\
         \n\
         [mcp_servers.saebyeok]\n\
         command = {}\n\
         args = [{args_toml}]\n\
         {TOML_END_MARKER}",
        json_escape_str(BRAND_DISPLAY_NAME),
        json_escape_str(&base_url),
        json_escape_str(&opts.model),
        json_escape_str(&cmd),
    )
}

/// Merges the `# BEGIN SAEBYEOK MANAGED` block into Codex `config.toml`.
pub fn merge_codex_toml(existing_text: Option<&str>, opts: &ConnectOptions) -> Result<String, String> {
    let block = render_codex_managed_block(opts);
    let raw = match existing_text {
        Some(t) if !t.is_empty() => t,
        _ => return Ok(format!("{block}\n")),
    };

    let lines: Vec<&str> = raw.lines().collect();
    let begin_idx = lines.iter().position(|l| l.trim() == TOML_BEGIN_MARKER);
    let end_idx = lines.iter().position(|l| l.trim() == TOML_END_MARKER);

    match (begin_idx, end_idx) {
        (Some(b), Some(e)) if b <= e => {
            let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 16);
            for l in &lines[..b] {
                out_lines.push((*l).to_owned());
            }
            for bl in block.lines() {
                out_lines.push(bl.to_owned());
            }
            for l in &lines[e + 1..] {
                out_lines.push((*l).to_owned());
            }
            let mut out = out_lines.join("\n");
            out.push('\n');
            Ok(out)
        }
        (None, None) => {
            let trimmed_end = raw.trim_end_matches(['\r', '\n']);
            if trimmed_end.is_empty() {
                Ok(format!("{block}\n"))
            } else {
                Ok(format!("{trimmed_end}\n\n{block}\n"))
            }
        }
        _ => Err(format!(
            "unbalanced '{TOML_BEGIN_MARKER}' / '{TOML_END_MARKER}' markers in Codex config.toml"
        )),
    }
}

/// Renders Herdr agent-detection manifest TOML for `saebyeokctl acp`.
#[must_use]
pub fn render_herdr_manifest_toml(opts: &ConnectOptions) -> String {
    format!(
        "# Auto-generated by saebyeokctl connect herdr\n\
         id = \"daehan-saebyeok\"\n\
         display_name = {}\n\
         binary = {}\n\
         protocol = \"acp\"\n\
         endpoint = {}\n\
         model = {}\n",
        json_escape_str(BRAND_DISPLAY_NAME),
        json_escape_str(&opts.saebyeokctl_bin),
        json_escape_str(&opts.endpoint),
        json_escape_str(&opts.model),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_json_pretty_handles_uint_and_rejects_jsonc() {
        let mut map = BTreeMap::new();
        map.insert("large_u64".to_owned(), JsonValue::Uint(u64::MAX));
        let rendered = format_json_pretty(&JsonValue::Object(map), 0);
        assert!(rendered.contains(&u64::MAX.to_string()));

        assert!(reject_jsonc_comments("{\"url\":\"http://127.0.0.1:18080\"}").is_ok());
        assert!(reject_jsonc_comments("{\n  // user comment\n  \"a\": 1\n}").is_err());
        assert!(reject_jsonc_comments("{\"a\": /* inline */ 1}").is_err());
    }

    #[test]
    fn merge_orca_settings_preserves_existing_keys_and_sibling_overrides() {
        let existing = r#"{"theme":"dark","agentCmdOverrides":{"claude":"/usr/bin/claude"}}"#;
        let opts = ConnectOptions {
            target: ConnectTarget::Orca,
            apply: false,
            endpoint: "http://127.0.0.1:18080".to_owned(),
            model: DEFAULT_MODEL_NAME.to_owned(),
            saebyeokctl_bin: "/opt/saebyeok/bin/saebyeokctl".to_owned(),
            ssh_host: None,
            home_dir: PathBuf::from("unused"),
            workspace_dir: None,
            orca_config_path: None,
        };
        let merged = merge_orca_settings_json(Some(existing), &opts).expect("merge orca");
        let parsed = parse_json(&merged).expect("parse merged");
        assert_eq!(parsed.get("theme").and_then(JsonValue::as_str), Some("dark"));
        let ov = parsed.get("agentCmdOverrides").unwrap();
        assert_eq!(
            ov.get("claude").and_then(JsonValue::as_str),
            Some("/usr/bin/claude")
        );
        assert_eq!(
            ov.get("opencode2").and_then(JsonValue::as_str),
            Some("/opt/saebyeok/bin/saebyeokctl")
        );
    }
}
