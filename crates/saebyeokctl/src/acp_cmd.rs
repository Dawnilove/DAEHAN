// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Native Agent Client Protocol (`ACP v1`) NDJSON JSON-RPC 2.0 `stdio` bridge (`saebyeokctl acp`)
//! connecting Orca Desktop/Mobile (`opencode2` slot) directly to the local
//! `대한-새벽 (DAEHAN-SAEBYEOK)` loopback gateway (`0` external crates, `#![forbid(unsafe_code)]`,
//! `0` shell invocations, `0` cloud fallback).

use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_core::{json_escape_str, parse_json, JsonValue};

use crate::mcp_server::DEFAULT_BRIDGE_URL;
use crate::openai_wire::{BRAND_DISPLAY_NAME, DEFAULT_RESIDENT_MODEL_ID};
use crate::token_store::load_bearer_token_file_strict;

/// Canonical CLI `--version` banner satisfying Orca `opencode2` `>= 2.0.14` semver probe.
pub const ACP_CLI_VERSION_BANNER: &str = "daehan-saebyeok 2.1.0 (saebyeokctl, acp-1)";
/// Canonical semantic version reported in ACP `initialize.agentInfo.version`.
pub const ACP_AGENT_VERSION: &str = "2.1.0";
/// Canonical machine identifier reported in ACP `initialize.agentInfo.name`.
pub const ACP_AGENT_NAME: &str = "daehan-saebyeok";

/// Hard upper bound on a single inbound ACP NDJSON line (`16 MiB` to permit base64 VLM images).
pub const MAX_ACP_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum conversation turns retained per ACP session to bound resident memory.
const MAX_SESSION_HISTORY_MESSAGES: usize = 64;

static ACP_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validated configuration for `saebyeokctl acp`.
#[derive(Debug, Clone)]
pub struct AcpConfig {
    pub endpoint_url: String,
    pub host_header: String,
    pub gateway_addr: SocketAddr,
    pub default_model: String,
    pub bearer_token: Option<String>,
}

impl AcpConfig {
    /// Parses and validates a loopback-only HTTP gateway URL (`127.0.0.1`, `localhost`, `[::1]`).
    pub fn from_endpoint(
        raw_url: &str,
        default_model: String,
        bearer_token: Option<String>,
    ) -> Result<Self, String> {
        let (endpoint_url, host_header, gateway_addr) = parse_loopback_http_endpoint(raw_url)?;
        let model = if default_model.trim().is_empty() {
            DEFAULT_RESIDENT_MODEL_ID.to_owned()
        } else {
            default_model.trim().to_owned()
        };
        Ok(Self {
            endpoint_url,
            host_header,
            gateway_addr,
            default_model: model,
            bearer_token,
        })
    }
}

#[derive(Debug, Clone)]
struct SessionTurnMessage {
    role: &'static str,
    content_json: String,
}

#[derive(Debug, Clone)]
struct AcpSessionState {
    model_id: String,
    reasoning_effort: Option<String>,
    history: Vec<SessionTurnMessage>,
}

struct ActivePromptHandle {
    request_id_json: String,
    cancel_flag: Arc<AtomicBool>,
    stream_slot: Arc<Mutex<Option<TcpStream>>>,
}

impl ActivePromptHandle {
    fn trigger_cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(guard) = self.stream_slot.lock() {
            if let Some(ref sock) = *guard {
                let _ = sock.shutdown(Shutdown::Both);
            }
        }
    }
}

struct SharedStdoutWriter<W: Write + Send> {
    inner: Mutex<W>,
}

impl<W: Write + Send> SharedStdoutWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            inner: Mutex::new(writer),
        }
    }

    fn write_ndjson_line(&self, json_line: &str) -> Result<(), String> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "ACP stdout writer mutex poisoned".to_owned())?;
        guard
            .write_all(json_line.as_bytes())
            .and_then(|()| guard.write_all(b"\n"))
            .and_then(|()| guard.flush())
            .map_err(|e| format!("ACP stdout write error: {e}"))
    }
}

pub(crate) fn parse_loopback_http_endpoint(
    raw_url: &str,
) -> Result<(String, String, SocketAddr), String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("endpoint URL must not be empty or contain control characters".to_owned());
    }
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("endpoint URL must use http:// loopback scheme (got '{trimmed}')"))?;
    if rest.contains('@') || rest.contains('?') || rest.contains('#') {
        return Err(format!(
            "endpoint URL contains forbidden userinfo/query/fragment: '{trimmed}'"
        ));
    }
    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if !path_part.is_empty() && path_part != "/" {
        return Err(format!(
            "endpoint URL must not include a non-root path: '{trimmed}'"
        ));
    }
    if authority.is_empty() {
        return Err("endpoint URL missing host".to_owned());
    }
    let (host_str, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let close_idx = after_bracket
            .find(']')
            .ok_or_else(|| format!("malformed IPv6 host in endpoint URL: '{trimmed}'"))?;
        let host = &after_bracket[..close_idx];
        let rem = &after_bracket[close_idx + 1..];
        let port = match rem {
            "" => None,
            s if s.starts_with(':') => Some(&s[1..]),
            _ => return Err(format!("malformed port in endpoint URL: '{trimmed}'")),
        };
        (host, port)
    } else if let Some((h, p)) = authority.split_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };

    let ip = match host_str.to_ascii_lowercase().as_str() {
        "127.0.0.1" | "localhost" => IpAddr::V4(Ipv4Addr::LOCALHOST),
        "::1" => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => {
            return Err(format!(
                "SSRF guard: non-loopback endpoint host '{other}' rejected (only 127.0.0.1, localhost, ::1 allowed)"
            ));
        }
    };
    let port = match port_str {
        Some(p) => {
            let parsed = p
                .parse::<u16>()
                .map_err(|_| format!("invalid port '{p}' in endpoint URL"))?;
            if parsed == 0 {
                return Err("endpoint URL port must be >= 1".to_owned());
            }
            parsed
        }
        None => 80,
    };
    let host_header = if ip.is_ipv6() {
        format!("[::1]:{port}")
    } else {
        format!("127.0.0.1:{port}")
    };
    let base_url = format!("http://{host_header}");
    Ok((base_url, host_header, SocketAddr::new(ip, port)))
}

fn sanitize_env_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn default_acp_token_candidates() -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(4);
    if let Some(xdg_state) = env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        out.push(PathBuf::from(xdg_state).join("saebyeok").join("acp_token"));
    }
    if let Some(home) = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
    {
        let h = PathBuf::from(home);
        out.push(h.join(".local").join("state").join("saebyeok").join("acp_token"));
        if let Some(xdg_cfg) = env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            out.push(PathBuf::from(xdg_cfg).join("saebyeok").join("acp_token"));
        }
        out.push(h.join(".config").join("saebyeok").join("acp_token"));
    }
    out
}

/// Resolves Bearer token strictly without ever exposing secrets on CLI `argv`.
///
/// Priority:
/// 1. Explicit `--token-file <0600 PATH>` (fail-closed if unreadable or insecure permissions).
/// 2. `SAEBYEOK_API_KEY` environment variable, then `OPENAI_API_KEY`.
/// 3. Default `0600` token files (`$XDG_STATE_HOME/saebyeok/acp_token`,
///    `~/.local/state/saebyeok/acp_token`, `~/.config/saebyeok/acp_token`).
pub fn resolve_acp_bearer_token(explicit_token_file: Option<&Path>) -> Result<Option<String>, String> {
    if let Some(path) = explicit_token_file {
        let tok = load_bearer_token_file_strict(path)?;
        return Ok(Some(tok));
    }
    if let Ok(val) = env::var("SAEBYEOK_API_KEY") {
        if let Some(tok) = sanitize_env_token(&val) {
            return Ok(Some(tok));
        }
    }
    if let Ok(val) = env::var("OPENAI_API_KEY") {
        if let Some(tok) = sanitize_env_token(&val) {
            return Ok(Some(tok));
        }
    }
    for cand in default_acp_token_candidates() {
        if cand.exists() {
            let tok = load_bearer_token_file_strict(&cand)?;
            return Ok(Some(tok));
        }
    }
    Ok(None)
}

fn jsonrpc_ok(id_json: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"result\":{result_json}}}")
}

fn jsonrpc_err(id_json: &str, code: i32, message: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"error\":{{\"code\":{code},\"message\":{}}}}}",
        json_escape_str(message)
    )
}

fn build_initialize_result_json() -> String {
    format!(
        "{{\"protocolVersion\":1,\
          \"agentCapabilities\":{{\"loadSession\":false,\"promptCapabilities\":{{\"image\":true,\"embeddedContext\":true}}}},\
          \"agentInfo\":{{\"name\":{},\"title\":{},\"version\":{}}}}}",
        json_escape_str(ACP_AGENT_NAME),
        json_escape_str(BRAND_DISPLAY_NAME),
        json_escape_str(ACP_AGENT_VERSION),
    )
}

fn probe_gateway_models(cfg: &AcpConfig) -> Vec<String> {
    let Ok(mut stream) = TcpStream::connect_timeout(&cfg.gateway_addr, Duration::from_millis(800)) else {
        return Vec::new();
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1200)));
    let auth_hdr = cfg
        .bearer_token
        .as_deref()
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "GET /v1/models HTTP/1.1\r\nHost: {}\r\n{auth_hdr}Connection: close\r\n\r\n",
        cfg.host_header
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return Vec::new();
    }
    let mut raw = Vec::new();
    if stream.take(256 * 1024).read_to_end(&mut raw).is_err() {
        return Vec::new();
    }
    let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Vec::new();
    };
    let head = String::from_utf8_lossy(&raw[..sep]);
    let status_ok = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        == Some(200);
    if !status_ok {
        return Vec::new();
    }
    let Ok(body_str) = std::str::from_utf8(&raw[sep + 4..]) else {
        return Vec::new();
    };
    let Ok(parsed) = parse_json(body_str.trim()) else {
        return Vec::new();
    };
    let Some(arr) = parsed.get("data").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    for item in arr {
        if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
            let trimmed = id.trim();
            if !trimmed.is_empty() && !ids.iter().any(|existing| existing == trimmed) {
                ids.push(trimmed.to_owned());
            }
        }
    }
    ids
}

fn build_session_new_result_json(session_id: &str, current_model: &str, extra_models: &[String]) -> String {
    let mut model_entries = Vec::new();
    let mut seen = Vec::new();

    let push_entry = |id: &str, entries: &mut Vec<String>, seen_ids: &mut Vec<String>| {
        if seen_ids.iter().any(|s| s == id) {
            return;
        }
        seen_ids.push(id.to_owned());
        let display_name = if id == DEFAULT_RESIDENT_MODEL_ID {
            BRAND_DISPLAY_NAME.to_owned()
        } else {
            format!("{BRAND_DISPLAY_NAME} · {id}")
        };
        entries.push(format!(
            "{{\"modelId\":{},\"name\":{},\"description\":{}}}",
            json_escape_str(id),
            json_escape_str(&display_name),
            json_escape_str("대한-새벽 로컬 상주 추론 엔진 (0-Cloud Loopback)")
        ));
    };

    push_entry(current_model, &mut model_entries, &mut seen);
    push_entry(DEFAULT_RESIDENT_MODEL_ID, &mut model_entries, &mut seen);
    for m in extra_models {
        push_entry(m, &mut model_entries, &mut seen);
    }

    format!(
        "{{\"sessionId\":{},\"models\":{{\"currentModelId\":{},\"availableModels\":[{}]}}}}",
        json_escape_str(session_id),
        json_escape_str(current_model),
        model_entries.join(",")
    )
}

/// Converts ACP `session/prompt` content blocks into an OpenAI `/v1/chat/completions`
/// `content` JSON value (plain string for text-only, array of `text`/`image_url` parts when VLM
/// image blocks are attached).
fn convert_acp_prompt_blocks_to_openai_content(prompt_val: &JsonValue) -> Result<String, String> {
    if let Some(s) = prompt_val.as_str() {
        if s.trim().is_empty() {
            return Err("session/prompt text must not be empty".to_owned());
        }
        return Ok(json_escape_str(s));
    }
    let blocks = prompt_val
        .as_array()
        .ok_or_else(|| "session/prompt 'prompt' must be an array of content blocks".to_owned())?;
    if blocks.is_empty() {
        return Err("session/prompt 'prompt' array must not be empty".to_owned());
    }

    let mut text_segments = Vec::new();
    let mut parts_json = Vec::new();
    let mut has_image = false;

    for (idx, blk) in blocks.iter().enumerate() {
        let btype = blk
            .get("type")
            .and_then(JsonValue::as_str)
            .unwrap_or("text");
        match btype {
            "text" => {
                if let Some(t) = blk.get("text").and_then(JsonValue::as_str) {
                    if !t.is_empty() {
                        text_segments.push(t.to_owned());
                        parts_json.push(format!(
                            "{{\"type\":\"text\",\"text\":{}}}",
                            json_escape_str(t)
                        ));
                    }
                }
            }
            "resource" => {
                if let Some(res) = blk.get("resource") {
                    let uri = res.get("uri").and_then(JsonValue::as_str).unwrap_or("");
                    if let Some(txt) = res.get("text").and_then(JsonValue::as_str) {
                        let formatted = if uri.is_empty() {
                            txt.to_owned()
                        } else {
                            format!("[Context: {uri}]\n{txt}")
                        };
                        text_segments.push(formatted.clone());
                        parts_json.push(format!(
                            "{{\"type\":\"text\",\"text\":{}}}",
                            json_escape_str(&formatted)
                        ));
                    } else if let (Some(blob), Some(mime)) = (
                        res.get("blob").and_then(JsonValue::as_str),
                        res.get("mimeType").and_then(JsonValue::as_str),
                    ) {
                        if mime.starts_with("image/") {
                            has_image = true;
                            let data_uri = format!("data:{};base64,{}", mime.trim(), blob.trim());
                            parts_json.push(format!(
                                "{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}",
                                json_escape_str(&data_uri)
                            ));
                        }
                    }
                }
            }
            "resource_link" => {
                let uri = blk.get("uri").and_then(JsonValue::as_str).unwrap_or("");
                let name = blk.get("name").and_then(JsonValue::as_str).unwrap_or(uri);
                if !uri.is_empty() {
                    let note = format!("[Referenced resource: {name} ({uri})]");
                    text_segments.push(note.clone());
                    parts_json.push(format!(
                        "{{\"type\":\"text\",\"text\":{}}}",
                        json_escape_str(&note)
                    ));
                }
            }
            "image" => {
                has_image = true;
                let url = if let Some(uri) = blk
                    .get("uri")
                    .and_then(JsonValue::as_str)
                    .filter(|s| s.starts_with("data:") || s.starts_with("sensory://"))
                {
                    uri.to_owned()
                } else {
                    let data = blk
                        .get("data")
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            format!("session/prompt image block[{idx}] missing base64 'data'")
                        })?;
                    let mime = blk
                        .get("mimeType")
                        .or_else(|| blk.get("media_type"))
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("image/png");
                    format!("data:{};base64,{}", mime.trim(), data.trim())
                };
                parts_json.push(format!(
                    "{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}",
                    json_escape_str(&url)
                ));
            }
            other => {
                return Err(format!(
                    "unsupported ACP prompt block type '{other}' at index {idx}"
                ));
            }
        }
    }

    if parts_json.is_empty() {
        return Err("session/prompt contained no usable text or image blocks".to_owned());
    }

    if !has_image {
        Ok(json_escape_str(&text_segments.join("\n")))
    } else {
        Ok(format!("[{}]", parts_json.join(",")))
    }
}

/// Reads a single bounded line (`<= max_bytes`) using byte-level `read_until(b'\n')` so multi-byte
/// UTF-8 (Korean/emoji) sequences never tear across internal buffer boundaries.
fn read_bounded_utf8_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<Result<String, String>>, String> {
    let mut buf = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| format!("ACP stdin read failed: {e}"))?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take_len = nl_pos + 1;
            if buf.len().saturating_add(take_len) > max_bytes {
                reader.consume(take_len);
                return Ok(Some(Err(format!(
                    "ACP NDJSON line exceeds {max_bytes}-byte limit"
                ))));
            }
            buf.extend_from_slice(&available[..take_len]);
            reader.consume(take_len);
            break;
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            // Drain remaining bytes until '\n' or EOF so the next frame starts cleanly.
            loop {
                let rem = reader
                    .fill_buf()
                    .map_err(|e| format!("ACP stdin drain failed: {e}"))?;
                if rem.is_empty() {
                    break;
                }
                if let Some(pos) = rem.iter().position(|&b| b == b'\n') {
                    reader.consume(pos + 1);
                    break;
                }
                let n = rem.len();
                reader.consume(n);
            }
            return Ok(Some(Err(format!(
                "ACP NDJSON line exceeds {max_bytes}-byte limit"
            ))));
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }

    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    match String::from_utf8(buf) {
        Ok(s) => Ok(Some(Ok(s))),
        Err(_) => Ok(Some(Err("ACP NDJSON line is not valid UTF-8".to_owned()))),
    }
}

enum SocketLineOutcome {
    Line(String),
    Eof,
    Cancelled,
}

/// Cancellable socket line reader using `25 ms` read-timeout slices so `session/cancel` wakes an
/// in-flight prefill or SSE stream in `<= 25 ms` even on Linux kernels where cross-thread
/// `shutdown(SHUT_RDWR)` does not interrupt an already-blocked `recv()` syscall.
fn read_cancellable_socket_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    cancel_flag: &AtomicBool,
    idle_timeout: Duration,
) -> Result<SocketLineOutcome, String> {
    let mut buf = Vec::new();
    let mut last_activity = Instant::now();
    loop {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(SocketLineOutcome::Cancelled);
        }
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok(SocketLineOutcome::Cancelled);
                }
                if last_activity.elapsed() >= idle_timeout {
                    return Err(format!(
                        "gateway HTTP/SSE read timed out after {} s",
                        idle_timeout.as_secs()
                    ));
                }
                continue;
            }
            Err(e) => {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok(SocketLineOutcome::Cancelled);
                }
                return Err(format!("gateway socket read failed: {e}"));
            }
        };
        if available.is_empty() {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(SocketLineOutcome::Cancelled);
            }
            if buf.is_empty() {
                return Ok(SocketLineOutcome::Eof);
            }
            break;
        }
        last_activity = Instant::now();
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take_len = nl_pos + 1;
            if buf.len().saturating_add(take_len) > max_bytes {
                reader.consume(take_len);
                return Err(format!("gateway line exceeds {max_bytes}-byte limit"));
            }
            buf.extend_from_slice(&available[..take_len]);
            reader.consume(take_len);
            break;
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            return Err(format!("gateway line exceeds {max_bytes}-byte limit"));
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }

    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(SocketLineOutcome::Line)
        .map_err(|_| "gateway line is not valid UTF-8".to_owned())
}

struct PromptStreamOutcome {
    assistant_text: String,
    stop_reason: &'static str,
    input_tokens: u64,
    output_tokens: u64,
}

fn emit_session_chunk<W: Write + Send>(
    out: &SharedStdoutWriter<W>,
    session_id: &str,
    update_kind: &str,
    text: &str,
) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    let msg = format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"sessionId\":{},\"update\":{{\"sessionUpdate\":{},\"content\":{{\"type\":\"text\",\"text\":{}}}}}}}}}",
        json_escape_str(session_id),
        json_escape_str(update_kind),
        json_escape_str(text),
    );
    out.write_ndjson_line(&msg)
}

fn execute_streaming_prompt<W: Write + Send>(
    cfg: &AcpConfig,
    session_id: &str,
    model_id: &str,
    reasoning_effort: Option<&str>,
    history_snapshot: &[SessionTurnMessage],
    user_content_json: &str,
    handle: &ActivePromptHandle,
    out: &SharedStdoutWriter<W>,
) -> Result<PromptStreamOutcome, String> {
    if handle.cancel_flag.load(Ordering::Acquire) {
        return Ok(PromptStreamOutcome {
            assistant_text: String::new(),
            stop_reason: "cancelled",
            input_tokens: 0,
            output_tokens: 0,
        });
    }

    let mut messages_json = Vec::with_capacity(history_snapshot.len() + 1);
    for m in history_snapshot {
        messages_json.push(format!(
            "{{\"role\":{},\"content\":{}}}",
            json_escape_str(m.role),
            m.content_json
        ));
    }
    messages_json.push(format!(
        "{{\"role\":\"user\",\"content\":{user_content_json}}}"
    ));

    let effort_field = reasoning_effort
        .filter(|e| !e.trim().is_empty())
        .map(|e| format!("\"reasoning_effort\":{},", json_escape_str(e)))
        .unwrap_or_default();
    let body = format!(
        "{{\"model\":{},{effort_field}\"messages\":[{}],\"stream\":true,\"stream_options\":{{\"include_usage\":true}}}}",
        json_escape_str(model_id),
        messages_json.join(",")
    );

    let stream = TcpStream::connect_timeout(&cfg.gateway_addr, Duration::from_secs(3))
        .map_err(|e| format!("failed to connect to local SAEBYEOK gateway {}: {e}", cfg.endpoint_url))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));

    if let Ok(cloned) = stream.try_clone() {
        if let Ok(mut slot) = handle.stream_slot.lock() {
            *slot = Some(cloned);
        }
    }
    if handle.cancel_flag.load(Ordering::Acquire) {
        let _ = stream.shutdown(Shutdown::Both);
        return Ok(PromptStreamOutcome {
            assistant_text: String::new(),
            stop_reason: "cancelled",
            input_tokens: 0,
            output_tokens: 0,
        });
    }

    let auth_hdr = cfg
        .bearer_token
        .as_deref()
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {}\r\n\
         {auth_hdr}\
         Content-Type: application/json\r\n\
         Accept: text/event-stream\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        cfg.host_header,
        body.len()
    );

    let mut writer_sock = stream
        .try_clone()
        .map_err(|e| format!("socket clone failed: {e}"))?;
    if let Err(e) = writer_sock
        .write_all(req.as_bytes())
        .and_then(|()| writer_sock.flush())
    {
        if handle.cancel_flag.load(Ordering::Acquire) {
            return Ok(PromptStreamOutcome {
                assistant_text: String::new(),
                stop_reason: "cancelled",
                input_tokens: 0,
                output_tokens: 0,
            });
        }
        return Err(format!("gateway HTTP write failed: {e}"));
    }
    drop(writer_sock);

    let idle_limit = Duration::from_secs(300);
    let mut reader = BufReader::new(stream);
    let status_line = match read_cancellable_socket_line(
        &mut reader,
        16 * 1024,
        &handle.cancel_flag,
        idle_limit,
    )? {
        SocketLineOutcome::Cancelled => {
            return Ok(PromptStreamOutcome {
                assistant_text: String::new(),
                stop_reason: "cancelled",
                input_tokens: 0,
                output_tokens: 0,
            });
        }
        SocketLineOutcome::Eof => {
            return Err("gateway closed connection before sending HTTP status".to_owned());
        }
        SocketLineOutcome::Line(s) => s,
    };

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line from gateway: '{}'", status_line.trim()))?;

    let mut content_length: Option<usize> = None;
    loop {
        match read_cancellable_socket_line(
            &mut reader,
            16 * 1024,
            &handle.cancel_flag,
            Duration::from_secs(30),
        )? {
            SocketLineOutcome::Cancelled => {
                return Ok(PromptStreamOutcome {
                    assistant_text: String::new(),
                    stop_reason: "cancelled",
                    input_tokens: 0,
                    output_tokens: 0,
                });
            }
            SocketLineOutcome::Eof => break,
            SocketLineOutcome::Line(hdr) => {
                if hdr.is_empty() {
                    break;
                }
                if let Some((k, v)) = hdr.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_length = v.trim().parse::<usize>().ok();
                    }
                }
            }
        }
    }

    if status_code != 200 {
        let _ = reader.get_mut().set_read_timeout(Some(Duration::from_secs(3)));
        let mut err_buf = Vec::new();
        let cap = content_length.unwrap_or(65_536).min(65_536);
        let _ = reader.take(cap as u64).read_to_end(&mut err_buf);
        let err_body = String::from_utf8_lossy(&err_buf);
        if status_code == 401 || status_code == 403 {
            return Err(format!(
                "gateway HTTP {status_code} authentication/RBAC rejected request (configure --token-file <0600 PATH>, ~/.local/state/saebyeok/acp_token, or SAEBYEOK_API_KEY): {}",
                err_body.trim()
            ));
        }
        return Err(format!(
            "gateway returned HTTP {status_code}: {}",
            err_body.trim()
        ));
    }

    let mut assistant_text = String::new();
    let mut stop_reason: &'static str = "end_turn";
    let mut input_tokens = 0u64;
    let mut output_tokens = 0u64;

    loop {
        let next_line = match read_cancellable_socket_line(
            &mut reader,
            1024 * 1024,
            &handle.cancel_flag,
            idle_limit,
        ) {
            Ok(SocketLineOutcome::Line(line)) => line,
            Ok(SocketLineOutcome::Cancelled) => {
                return Ok(PromptStreamOutcome {
                    assistant_text,
                    stop_reason: "cancelled",
                    input_tokens,
                    output_tokens,
                });
            }
            Ok(SocketLineOutcome::Eof) => break,
            Err(e) => {
                if handle.cancel_flag.load(Ordering::Acquire) {
                    return Ok(PromptStreamOutcome {
                        assistant_text,
                        stop_reason: "cancelled",
                        input_tokens,
                        output_tokens,
                    });
                }
                return Err(e);
            }
        };

        let trimmed = next_line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let Some(data_str) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = data_str.trim();
        if payload == "[DONE]" {
            break;
        }
        let Ok(chunk_json) = parse_json(payload) else {
            continue;
        };
        if let Some(err_obj) = chunk_json.get("error") {
            let msg = err_obj
                .get("message")
                .and_then(JsonValue::as_str)
                .unwrap_or("gateway stream error");
            return Err(format!("gateway stream error: {msg}"));
        }
        if let Some(usage) = chunk_json.get("usage") {
            if let Some(p) = usage.get("prompt_tokens").and_then(JsonValue::as_u64) {
                input_tokens = p;
            }
            if let Some(c) = usage.get("completion_tokens").and_then(JsonValue::as_u64) {
                output_tokens = c;
            }
        }
        if let Some(choices) = chunk_json.get("choices").and_then(JsonValue::as_array) {
            for choice in choices {
                if let Some(delta) = choice.get("delta") {
                    if let Some(thought) = delta
                        .get("reasoning_content")
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        emit_session_chunk(out, session_id, "agent_thought_chunk", thought)?;
                    }
                    if let Some(txt) = delta
                        .get("content")
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        assistant_text.push_str(txt);
                        emit_session_chunk(out, session_id, "agent_message_chunk", txt)?;
                    }
                    if let Some(tool_calls) = delta.get("tool_calls").and_then(JsonValue::as_array)
                    {
                        for tc in tool_calls {
                            if let Some(func) = tc.get("function") {
                                let name =
                                    func.get("name").and_then(JsonValue::as_str).unwrap_or("");
                                let args = func
                                    .get("arguments")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("");
                                let rendered = if !name.is_empty() {
                                    format!("\n<tool_call>{{\"name\":{},\"arguments\":{args}}}", json_escape_str(name))
                                } else {
                                    args.to_owned()
                                };
                                if !rendered.is_empty() {
                                    assistant_text.push_str(&rendered);
                                    emit_session_chunk(
                                        out,
                                        session_id,
                                        "agent_message_chunk",
                                        &rendered,
                                    )?;
                                }
                            }
                        }
                    }
                }
                if let Some(fr) = choice.get("finish_reason").and_then(JsonValue::as_str) {
                    if fr == "length" {
                        stop_reason = "max_tokens";
                    }
                }
            }
        }
    }

    if handle.cancel_flag.load(Ordering::Acquire) {
        stop_reason = "cancelled";
    }
    Ok(PromptStreamOutcome {
        assistant_text,
        stop_reason,
        input_tokens,
        output_tokens,
    })
}

/// Runs the ACP v1 NDJSON JSON-RPC 2.0 loop over arbitrary `Read` / `Write` streams.
///
/// `session/prompt` runs asynchronously on a worker thread so inbound `session/cancel` frames on
/// `reader` preempt in-flight HTTP SSE streams immediately (`< 50 ms`) via `TcpStream::shutdown`.
pub fn run_acp_stdio_with_io<R, W>(reader: R, writer: W, cfg: AcpConfig) -> Result<(), String>
where
    R: Read + Send + 'static,
    W: Write + Send + 'static,
{
    let cfg = Arc::new(cfg);
    let out = Arc::new(SharedStdoutWriter::new(writer));
    let sessions: Arc<Mutex<BTreeMap<String, AcpSessionState>>> =
        Arc::new(Mutex::new(BTreeMap::new()));
    let active_prompts: Arc<Mutex<BTreeMap<String, Arc<ActivePromptHandle>>>> =
        Arc::new(Mutex::new(BTreeMap::new()));
    let prompt_threads: Arc<Mutex<Vec<thread::JoinHandle<()>>>> =
        Arc::new(Mutex::new(Vec::new()));

    let mut buf_reader = BufReader::new(reader);
    while let Some(line_res) = read_bounded_utf8_line(&mut buf_reader, MAX_ACP_LINE_BYTES)? {
        let raw_line = match line_res {
            Ok(s) => s,
            Err(err_msg) => {
                out.write_ndjson_line(&jsonrpc_err("null", -32600, &err_msg))?;
                continue;
            }
        };
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let root = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                out.write_ndjson_line(&jsonrpc_err("null", -32700, &format!("Parse error: {e}")))?;
                continue;
            }
        };

        let id_opt = root.get("id").map(JsonValue::to_json_string);
        let Some(method) = root.get("method").and_then(JsonValue::as_str) else {
            let id_json = id_opt.as_deref().unwrap_or("null");
            out.write_ndjson_line(&jsonrpc_err(
                id_json,
                -32600,
                "Invalid Request: missing method",
            ))?;
            continue;
        };
        let params = root.get("params");

        if method == "session/cancel" || method == "notifications/cancelled" {
            let target_sid = params
                .and_then(|p| p.get("sessionId"))
                .and_then(JsonValue::as_str);
            if let Ok(guard) = active_prompts.lock() {
                if let Some(sid) = target_sid {
                    if let Some(h) = guard.get(sid) {
                        h.trigger_cancel();
                    }
                } else {
                    for h in guard.values() {
                        h.trigger_cancel();
                    }
                }
            }
            if let Some(id_json) = id_opt {
                out.write_ndjson_line(&jsonrpc_ok(&id_json, "{}"))?;
            }
            continue;
        }

        if method.starts_with("notifications/") || id_opt.is_none() {
            continue;
        }
        let id_json = id_opt.unwrap_or_else(|| "null".to_owned());

        match method {
            "initialize" => {
                out.write_ndjson_line(&jsonrpc_ok(&id_json, &build_initialize_result_json()))?;
            }
            "authenticate" | "ping" => {
                out.write_ndjson_line(&jsonrpc_ok(&id_json, "{}"))?;
            }
            "session/new" => {
                let seq = ACP_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
                let session_id = format!("sb_acp_{}_{seq}", std::process::id());
                let extra_models = probe_gateway_models(&cfg);
                let model_id = cfg.default_model.clone();
                if let Ok(mut guard) = sessions.lock() {
                    guard.insert(
                        session_id.clone(),
                        AcpSessionState {
                            model_id: model_id.clone(),
                            reasoning_effort: None,
                            history: Vec::new(),
                        },
                    );
                }
                let res_json = build_session_new_result_json(&session_id, &model_id, &extra_models);
                out.write_ndjson_line(&jsonrpc_ok(&id_json, &res_json))?;
            }
            "session/set_model" | "session/setModel" => {
                let Some(sid) = params
                    .and_then(|p| p.get("sessionId"))
                    .and_then(JsonValue::as_str)
                else {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        "session/set_model requires 'sessionId'",
                    ))?;
                    continue;
                };
                let Some(new_model) = params
                    .and_then(|p| p.get("modelId"))
                    .and_then(JsonValue::as_str)
                    .filter(|s| !s.trim().is_empty())
                else {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        "session/set_model requires non-empty 'modelId'",
                    ))?;
                    continue;
                };
                let mut found = false;
                if let Ok(mut guard) = sessions.lock() {
                    if let Some(st) = guard.get_mut(sid) {
                        st.model_id = new_model.trim().to_owned();
                        found = true;
                    }
                }
                if found {
                    out.write_ndjson_line(&jsonrpc_ok(&id_json, "{}"))?;
                } else {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        &format!("unknown ACP sessionId '{sid}'"),
                    ))?;
                }
            }
            "session/set_config_option" | "session/set_mode" => {
                let Some(sid) = params
                    .and_then(|p| p.get("sessionId"))
                    .and_then(JsonValue::as_str)
                else {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        "missing 'sessionId'",
                    ))?;
                    continue;
                };
                let config_id = params
                    .and_then(|p| p.get("configId").or_else(|| p.get("modeId")))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let value_opt = params
                    .and_then(|p| p.get("value"))
                    .and_then(JsonValue::as_str);
                let mut found = false;
                if let Ok(mut guard) = sessions.lock() {
                    if let Some(st) = guard.get_mut(sid) {
                        found = true;
                        if matches!(
                            config_id,
                            "reasoning_effort" | "effort" | "thinking" | "thinking_budget"
                        ) {
                            if let Some(val) = value_opt {
                                let norm = val.trim().to_ascii_lowercase();
                                if matches!(norm.as_str(), "low" | "medium" | "high" | "none") {
                                    st.reasoning_effort = if norm == "none" {
                                        None
                                    } else {
                                        Some(norm)
                                    };
                                }
                            }
                        }
                    }
                }
                if !found {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        &format!("unknown ACP sessionId '{sid}'"),
                    ))?;
                } else if method == "session/set_config_option" {
                    out.write_ndjson_line(&jsonrpc_ok(&id_json, "{\"configOptions\":[]}"))?;
                } else {
                    out.write_ndjson_line(&jsonrpc_ok(&id_json, "{}"))?;
                }
            }
            "session/prompt" => {
                let Some(sid) = params
                    .and_then(|p| p.get("sessionId"))
                    .and_then(JsonValue::as_str)
                    .map(str::to_owned)
                else {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        "session/prompt requires 'sessionId'",
                    ))?;
                    continue;
                };
                let Some(prompt_val) = params.and_then(|p| p.get("prompt")) else {
                    out.write_ndjson_line(&jsonrpc_err(
                        &id_json,
                        -32602,
                        "session/prompt requires 'prompt' array",
                    ))?;
                    continue;
                };
                let user_content_json = match convert_acp_prompt_blocks_to_openai_content(prompt_val)
                {
                    Ok(c) => c,
                    Err(msg) => {
                        out.write_ndjson_line(&jsonrpc_err(&id_json, -32602, &msg))?;
                        continue;
                    }
                };

                let session_snapshot = {
                    let mut guard = sessions
                        .lock()
                        .map_err(|_| "ACP sessions mutex poisoned".to_owned())?;
                    let entry = guard.entry(sid.clone()).or_insert_with(|| AcpSessionState {
                        model_id: cfg.default_model.clone(),
                        reasoning_effort: None,
                        history: Vec::new(),
                    });
                    entry.clone()
                };

                let handle = Arc::new(ActivePromptHandle {
                    request_id_json: id_json.clone(),
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    stream_slot: Arc::new(Mutex::new(None)),
                });

                {
                    let mut active = active_prompts
                        .lock()
                        .map_err(|_| "ACP active_prompts mutex poisoned".to_owned())?;
                    if let Some(prev) = active.insert(sid.clone(), Arc::clone(&handle)) {
                        prev.trigger_cancel();
                    }
                }

                let cfg_clone = Arc::clone(&cfg);
                let out_clone = Arc::clone(&out);
                let sessions_clone = Arc::clone(&sessions);
                let active_clone = Arc::clone(&active_prompts);
                let handle_clone = Arc::clone(&handle);

                let jh = thread::spawn(move || {
                    let res = execute_streaming_prompt(
                        &cfg_clone,
                        &sid,
                        &session_snapshot.model_id,
                        session_snapshot.reasoning_effort.as_deref(),
                        &session_snapshot.history,
                        &user_content_json,
                        &handle_clone,
                        &out_clone,
                    );

                    if let Ok(mut active) = active_clone.lock() {
                        if active
                            .get(&sid)
                            .is_some_and(|cur| Arc::ptr_eq(cur, &handle_clone))
                        {
                            active.remove(&sid);
                        }
                    }

                    match res {
                        Ok(outcome) => {
                            if outcome.stop_reason != "cancelled" {
                                if let Ok(mut guard) = sessions_clone.lock() {
                                    if let Some(st) = guard.get_mut(&sid) {
                                        st.history.push(SessionTurnMessage {
                                            role: "user",
                                            content_json: user_content_json,
                                        });
                                        st.history.push(SessionTurnMessage {
                                            role: "assistant",
                                            content_json: json_escape_str(&outcome.assistant_text),
                                        });
                                        if st.history.len() > MAX_SESSION_HISTORY_MESSAGES {
                                            let excess =
                                                st.history.len() - MAX_SESSION_HISTORY_MESSAGES;
                                            st.history.drain(0..excess);
                                        }
                                    }
                                }
                            }
                            let result_json = if outcome.stop_reason == "cancelled" {
                                "{\"stopReason\":\"cancelled\"}".to_owned()
                            } else {
                                format!(
                                    "{{\"stopReason\":{},\"usage\":{{\"inputTokens\":{},\"outputTokens\":{}}}}}",
                                    json_escape_str(outcome.stop_reason),
                                    outcome.input_tokens,
                                    outcome.output_tokens,
                                )
                            };
                            let _ = out_clone.write_ndjson_line(&jsonrpc_ok(
                                &handle_clone.request_id_json,
                                &result_json,
                            ));
                        }
                        Err(err_msg) => {
                            if handle_clone.cancel_flag.load(Ordering::Acquire) {
                                let _ = out_clone.write_ndjson_line(&jsonrpc_ok(
                                    &handle_clone.request_id_json,
                                    "{\"stopReason\":\"cancelled\"}",
                                ));
                            } else {
                                eprintln!("[saebyeokctl acp] prompt error: {err_msg}");
                                let _ = out_clone.write_ndjson_line(&jsonrpc_err(
                                    &handle_clone.request_id_json,
                                    -32000,
                                    &err_msg,
                                ));
                            }
                        }
                    }
                });

                if let Ok(mut list) = prompt_threads.lock() {
                    // Opportunistically reap finished worker handles so Vec never leaks.
                    let mut remaining = Vec::with_capacity(list.len() + 1);
                    for old in list.drain(..) {
                        if old.is_finished() {
                            let _ = old.join();
                        } else {
                            remaining.push(old);
                        }
                    }
                    remaining.push(jh);
                    *list = remaining;
                }
            }
            other => {
                out.write_ndjson_line(&jsonrpc_err(
                    &id_json,
                    -32601,
                    &format!("Method not found: {other}"),
                ))?;
            }
        }
    }

    // Clean stdin EOF -> drain and join any already-dispatched prompt workers so piped/batch
    // JSON-RPC callers receive their final responses (explicit cancellation uses `session/cancel`).
    if let Ok(mut list) = prompt_threads.lock() {
        for jh in list.drain(..) {
            let _ = jh.join();
        }
    }
    Ok(())
}

/// CLI entrypoint for `saebyeokctl acp [--endpoint http://127.0.0.1:18080] [--token-file <0600 PATH>] [--model daehan-saebyeok]`.
pub fn cmd_acp(args: &[String]) -> Result<(), String> {
    let mut endpoint = DEFAULT_BRIDGE_URL.to_owned();
    let mut token_file: Option<PathBuf> = None;
    let mut model = DEFAULT_RESIDENT_MODEL_ID.to_owned();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" | "--bridge-url" => {
                i += 1;
                endpoint = args
                    .get(i)
                    .ok_or("--endpoint requires an http://127.0.0.1:<port> URL")?
                    .clone();
            }
            "--token-file" => {
                i += 1;
                token_file = Some(PathBuf::from(
                    args.get(i)
                        .ok_or("--token-file requires a 0600 token file path")?,
                ));
            }
            "--token" | "--api-key" => {
                return Err(
                    "plaintext token flag on CLI argv is forbidden (exposes secret in /proc/<pid>/cmdline); use --token-file <0600 PATH> or SAEBYEOK_API_KEY env"
                        .to_owned(),
                );
            }
            "--model" => {
                i += 1;
                model = args
                    .get(i)
                    .ok_or("--model requires a model identifier")?
                    .clone();
            }
            "--version" | "-V" => {
                println!("{ACP_CLI_VERSION_BANNER}");
                return Ok(());
            }
            "--help" | "-h" => {
                println!(
                    "Usage: saebyeokctl acp [--endpoint {DEFAULT_BRIDGE_URL}] [--token-file <0600 PATH>] [--model {DEFAULT_RESIDENT_MODEL_ID}]\n\
                     Native ACP v1 NDJSON JSON-RPC 2.0 stdio agent for Orca ({BRAND_DISPLAY_NAME})."
                );
                return Ok(());
            }
            // Orca or ACP runners may pass innocuous flags like `--stdio`; ignore `--stdio` safely.
            "--stdio" => {}
            other => return Err(format!("unknown acp option '{other}'")),
        }
        i += 1;
    }

    let bearer_token = resolve_acp_bearer_token(token_file.as_deref())?;
    let cfg = AcpConfig::from_endpoint(&endpoint, model, bearer_token)?;
    run_acp_stdio_with_io(io::stdin(), io::stdout(), cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::time::Instant;

    #[test]
    fn initialize_and_version_satisfy_orca_acp_v1_contract() {
        assert!(ACP_CLI_VERSION_BANNER.contains("2.1.0"));
        let init_json = build_initialize_result_json();
        let parsed = parse_json(&init_json).expect("valid initialize json");
        // protocolVersion MUST be integer 1 (u16), NEVER string "1"!
        assert_eq!(
            parsed.get("protocolVersion").and_then(JsonValue::as_u64),
            Some(1)
        );
        assert!(parsed.get("protocolVersion").and_then(JsonValue::as_str).is_none());
        assert_eq!(
            parsed
                .get("agentInfo")
                .and_then(|a| a.get("title"))
                .and_then(JsonValue::as_str),
            Some(BRAND_DISPLAY_NAME)
        );
        assert_eq!(
            parsed
                .get("agentCapabilities")
                .and_then(|c| c.get("promptCapabilities"))
                .and_then(|p| p.get("image")),
            Some(&JsonValue::Bool(true))
        );
    }

    #[test]
    fn prompt_blocks_convert_text_resource_and_jpeg_image_to_openai_multimodal() {
        let prompt = parse_json(
            r#"[{"type":"text","text":"이 사진을 분석해줘"},{"type":"image","mimeType":"image/jpeg","data":"/9j/4AAQ"}]"#,
        )
        .unwrap();
        let content = convert_acp_prompt_blocks_to_openai_content(&prompt).unwrap();
        let parsed = parse_json(&content).unwrap();
        let arr = parsed.as_array().expect("multimodal array");
        assert_eq!(arr.len(), 2);
        assert_eq!(
            arr[1]
                .get("image_url")
                .and_then(|u| u.get("url"))
                .and_then(JsonValue::as_str),
            Some("data:image/jpeg;base64,/9j/4AAQ")
        );
    }

    #[test]
    fn acp_stdio_streams_chunks_and_supports_live_cancel() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock sse");
        let addr = listener.local_addr().unwrap();

        let server_thread = thread::spawn(move || {
            // Connection 1: session/new /v1/models probe
            if let Ok((mut s1, _)) = listener.accept() {
                let mut b = [0u8; 1024];
                let _ = s1.read(&mut b);
                let body = r#"{"object":"list","data":[{"id":"daehan-saebyeok","object":"model"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s1.write_all(resp.as_bytes());
            }
            // Connection 2: session/prompt SSE stream
            if let Ok((mut s2, _)) = listener.accept() {
                let mut b = [0u8; 4096];
                let _ = s2.read(&mut b);
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                let _ = s2.write_all(head.as_bytes());
                let c1 = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"생각중\"},\"finish_reason\":null}]}\n\n";
                let c2 = "data: {\"choices\":[{\"delta\":{\"content\":\"안녕 새벽\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}\n\n";
                let done = "data: [DONE]\n\n";
                let _ = s2.write_all(c1.as_bytes());
                let _ = s2.write_all(c2.as_bytes());
                let _ = s2.write_all(done.as_bytes());
            }
        });

        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\",\"params\":{\"cwd\":\".\",\"mcpServers\":[]}}\n",
        );
        let shared_out: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));

        struct VecWriter(Arc<Mutex<Vec<u8>>>);
        impl Write for VecWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let cfg = AcpConfig::from_endpoint(
            &format!("http://127.0.0.1:{}", addr.port()),
            DEFAULT_RESIDENT_MODEL_ID.to_owned(),
            None,
        )
        .unwrap();

        // First verify initialize + session/new synchronously
        run_acp_stdio_with_io(
            Cursor::new(input.as_bytes().to_vec()),
            VecWriter(Arc::clone(&shared_out)),
            cfg.clone(),
        )
        .unwrap();

        let first_text = String::from_utf8(shared_out.lock().unwrap().clone()).unwrap();
        let first_lines: Vec<&str> = first_text.lines().collect();
        assert_eq!(first_lines.len(), 2);
        let snew = parse_json(first_lines[1]).unwrap();
        let sid = snew
            .get("result")
            .and_then(|r| r.get("sessionId"))
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_owned();

        // Now run session/prompt against Connection 2
        shared_out.lock().unwrap().clear();
        let prompt_line = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/prompt\",\"params\":{{\"sessionId\":{},\"prompt\":[{{\"type\":\"text\",\"text\":\"안녕\"}}]}}}}\n",
            json_escape_str(&sid)
        );
        run_acp_stdio_with_io(
            Cursor::new(prompt_line.into_bytes()),
            VecWriter(Arc::clone(&shared_out)),
            cfg,
        )
        .unwrap();
        let _ = server_thread.join();

        let second_text = String::from_utf8(shared_out.lock().unwrap().clone()).unwrap();
        assert!(second_text.contains("\"agent_thought_chunk\""));
        assert!(second_text.contains("\"agent_message_chunk\""));
        assert!(second_text.contains("안녕 새벽"));
        assert!(second_text.contains("\"stopReason\":\"end_turn\""));

        // Verify live cancellation < 100 ms when server stalls SSE stream
        let stall_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stall_addr = stall_listener.local_addr().unwrap();
        let stall_srv = thread::spawn(move || {
            if let Ok((mut s, _)) = stall_listener.accept() {
                let mut b = [0u8; 2048];
                let _ = s.read(&mut b);
                let _ = s.write_all(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"부분\"}}]}\n\n".as_bytes(),
                );
                // Hold stream open until client shuts socket down on session/cancel
                let mut drain = [0u8; 64];
                let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
                let _ = s.read(&mut drain);
            }
        });

        struct DelayedCancelReader {
            chunks: Vec<Vec<u8>>,
            idx: usize,
        }
        impl Read for DelayedCancelReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.idx >= self.chunks.len() {
                    thread::sleep(Duration::from_millis(40));
                    return Ok(0);
                }
                if self.idx == 1 {
                    thread::sleep(Duration::from_millis(30));
                }
                let src = &self.chunks[self.idx];
                let n = src.len().min(buf.len());
                buf[..n].copy_from_slice(&src[..n]);
                if n == src.len() {
                    self.idx += 1;
                } else {
                    self.chunks[self.idx].drain(0..n);
                }
                Ok(n)
            }
        }

        let cancel_out: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
        let stall_cfg = AcpConfig::from_endpoint(
            &format!("http://127.0.0.1:{}", stall_addr.port()),
            DEFAULT_RESIDENT_MODEL_ID.to_owned(),
            None,
        )
        .unwrap();
        let t0 = Instant::now();
        run_acp_stdio_with_io(
            DelayedCancelReader {
                chunks: vec![
                    "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"session/prompt\",\"params\":{\"sessionId\":\"s_cancel\",\"prompt\":[{\"type\":\"text\",\"text\":\"긴 요청\"}]}}\n".as_bytes().to_vec(),
                    b"{\"jsonrpc\":\"2.0\",\"method\":\"session/cancel\",\"params\":{\"sessionId\":\"s_cancel\"}}\n".to_vec(),
                ],
                idx: 0,
            },
            VecWriter(Arc::clone(&cancel_out)),
            stall_cfg,
        )
        .unwrap();
        let elapsed = t0.elapsed();
        let _ = stall_srv.join();
        let cancel_str = String::from_utf8(cancel_out.lock().unwrap().clone()).unwrap();
        assert!(
            cancel_str.contains("\"stopReason\":\"cancelled\""),
            "expected cancelled stopReason, got: {cancel_str}"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "cancel round-trip took too long: {elapsed:?}"
        );
    }
}
