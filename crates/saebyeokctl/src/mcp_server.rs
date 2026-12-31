// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust stdlib MCP JSON-RPC 2.0 stdio server (`saebyeokctl mcp-serve`) for Antigravity,
//! Claude Code, and Codex CLI (`0` external crates, `#![forbid(unsafe_code)]`, `0` shell).
//!
//! - Byte-level `read_until(b'\n')` framing prevents multi-byte UTF-8 (Korean/emoji) boundary
//!   tearing across `8 KiB` internal buffer chunks.
//! - Auto-detects both newline-delimited JSON-RPC (NDJSON) and LSP-style `Content-Length`
//!   framing on stdin, replying with matching framing on stdout.
//! - Strictly validates `--bridge-url` to loopback hosts (`127.0.0.1`, `localhost`, `[::1]`)
//!   and attaches local Bearer auth (`--token-file` / `SAEBYEOK_API_KEY`).

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use saebyeok_core::{json_escape_str, parse_json, JsonValue};

use crate::acp_cmd::resolve_acp_bearer_token;
use crate::token_store::{TOKEN_PREFIX, TOKEN_WIRE_LEN};

pub const DEFAULT_BRIDGE_URL: &str = "http://127.0.0.1:18080";
pub const MAX_MCP_MESSAGE_BYTES: usize = 256 * 1024;
const LEGACY_MCP_TOOL_PREFIX: &str = "daehan_";
const MAX_MCP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    Ndjson,
    ContentLength,
}

#[derive(Debug)]
enum FrameReadFailure {
    RecoverableNdjson(String),
    Fatal(String),
}

/// Strictly validated loopback-only HTTP/1.1 client targeting `saebyeokctl serve-openai`.
#[derive(Debug, Clone)]
pub struct LocalBridgeClient {
    base_url: String,
    host_header: String,
    addr: SocketAddr,
    bearer_token: Option<String>,
}

impl LocalBridgeClient {
    /// Parse and fail-closed validate a loopback-only `http://` bridge URL.
    pub fn from_url(raw_url: &str) -> Result<Self, String> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err(
                "bridge URL must not be empty or contain whitespace/control chars".to_owned(),
            );
        }
        let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
            format!("bridge URL must use http:// loopback scheme (got '{trimmed}')")
        })?;
        if rest.contains('@') || rest.contains('?') || rest.contains('#') {
            return Err(format!(
                "bridge URL contains forbidden userinfo/query/fragment: '{trimmed}'"
            ));
        }
        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if !path_part.is_empty() && path_part != "/" {
            return Err(format!(
                "bridge URL must not contain a non-root path: '{trimmed}'"
            ));
        }
        if authority.is_empty() {
            return Err("bridge URL missing host".to_owned());
        }

        let (host_str, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
            let close_idx = after_bracket
                .find(']')
                .ok_or_else(|| format!("malformed IPv6 host in bridge URL: '{trimmed}'"))?;
            let host = &after_bracket[..close_idx];
            let rem = &after_bracket[close_idx + 1..];
            let port = match rem {
                "" => None,
                s if s.starts_with(':') => Some(&s[1..]),
                _ => return Err(format!("malformed port in bridge URL: '{trimmed}'")),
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
                    "SSRF guard: non-loopback bridge host '{other}' rejected (only 127.0.0.1, localhost, or ::1 allowed)"
                ));
            }
        };

        let port = match port_str {
            Some(p) => {
                let parsed = p
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{p}' in bridge URL"))?;
                if parsed == 0 {
                    return Err("bridge URL port must be >= 1".to_owned());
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
        Ok(Self {
            base_url,
            host_header,
            addr: SocketAddr::new(ip, port),
            bearer_token: None,
        })
    }

    /// Attaches an optional Bearer token for authenticated loopback gateway calls.
    #[must_use]
    pub fn with_bearer_token(mut self, token: Option<String>) -> Self {
        self.bearer_token = token;
        self
    }

    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn request_json(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        timeout: Duration,
    ) -> Result<(u16, String), String> {
        if !path.starts_with('/') || path.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err(format!("invalid HTTP path '{path}'"));
        }
        let mut stream = TcpStream::connect_timeout(&self.addr, Duration::from_secs(3))
            .map_err(|e| format!("failed to connect to local bridge {}: {e}", self.base_url))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

        let auth_hdr = self
            .bearer_token
            .as_deref()
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let body_str = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\n\
             Host: {}\r\n\
             {auth_hdr}\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body_str}",
            self.host_header,
            body_str.len()
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("HTTP write failed: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("HTTP flush failed: {e}"))?;

        let mut raw = Vec::new();
        stream
            .take((MAX_HTTP_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut raw)
            .map_err(|e| format!("HTTP read failed: {e}"))?;
        if raw.len() > MAX_HTTP_RESPONSE_BYTES {
            return Err("bridge HTTP response exceeded 8 MiB limit".to_owned());
        }

        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| {
                "malformed HTTP response from bridge (missing header separator)".to_owned()
            })?;
        let head_str = String::from_utf8_lossy(&raw[..sep]);
        let status = head_str
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| "malformed HTTP status line from bridge".to_owned())?;

        let is_chunked = head_str.lines().any(|l| {
            l.split_once(':').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            })
        });
        let raw_body = &raw[sep + 4..];
        let body_bytes = if is_chunked {
            decode_chunked_body(raw_body)?
        } else {
            raw_body.to_vec()
        };
        let body_out = String::from_utf8_lossy(&body_bytes).into_owned();
        Ok((status, body_out))
    }
}

fn parse_chunk_size_hex(size_hex: &str) -> Result<usize, String> {
    if size_hex.is_empty() {
        return Err("empty chunk size in chunked response".to_owned());
    }
    let mut acc = 0usize;
    for b in size_hex.bytes() {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as usize,
            b'a'..=b'f' => (b - b'a' + 10) as usize,
            b'A'..=b'F' => (b - b'A' + 10) as usize,
            _ => return Err(format!("invalid chunk size '{size_hex}'")),
        };
        acc = acc
            .checked_mul(16)
            .and_then(|v| v.checked_add(digit))
            .ok_or_else(|| format!("chunk size overflow in '{size_hex}'"))?;
    }
    Ok(acc)
}

fn decode_chunked_body(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(rel_end) = input[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("malformed chunked response (missing chunk size CRLF)".to_owned());
        };
        let header_end = pos
            .checked_add(rel_end)
            .ok_or_else(|| "chunk header offset overflow".to_owned())?;
        let size_line = std::str::from_utf8(&input[pos..header_end])
            .map_err(|_| "invalid UTF-8 in chunk size".to_owned())?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = parse_chunk_size_hex(size_hex)?;
        pos = header_end
            .checked_add(2)
            .ok_or_else(|| "chunk data start overflow".to_owned())?;
        if chunk_len == 0 {
            break;
        }
        let data_end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| "chunk data end overflow".to_owned())?;
        let frame_end = data_end
            .checked_add(2)
            .ok_or_else(|| "chunk CRLF end overflow".to_owned())?;
        if frame_end > input.len() {
            return Err("truncated chunked response body".to_owned());
        }
        if &input[data_end..frame_end] != b"\r\n" {
            return Err("malformed chunked response (missing trailing chunk CRLF)".to_owned());
        }
        let new_total = out
            .len()
            .checked_add(chunk_len)
            .ok_or_else(|| "decoded chunked body size overflow".to_owned())?;
        if new_total > MAX_HTTP_RESPONSE_BYTES {
            return Err("decoded chunked response exceeded 8 MiB limit".to_owned());
        }
        out.extend_from_slice(&input[pos..data_end]);
        pos = frame_end;
    }
    Ok(out)
}

/// Byte-level bounded line reader (`read_until(b'\n')` semantics without UTF-8 boundary tearing).
/// Returns `Ok(None)` on clean EOF, `Ok(Some(Ok(bytes)))` on bounded line, or
/// `Ok(Some(Err(())))` after draining an oversized line past `max_bytes`.
fn read_raw_line_bounded<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<Result<Vec<u8>, ()>>, String> {
    let mut buf = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| format!("stdin read error: {e}"))?;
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
                return Ok(Some(Err(())));
            }
            buf.extend_from_slice(&available[..take_len]);
            reader.consume(take_len);
            break;
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            loop {
                let rem = reader
                    .fill_buf()
                    .map_err(|e| format!("stdin drain error: {e}"))?;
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
            return Ok(Some(Err(())));
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }
    Ok(Some(Ok(buf)))
}

fn trim_ascii_ws(bytes: &[u8]) -> &[u8] {
    let mut start = 0usize;
    let mut end = bytes.len();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    &bytes[start..end]
}

fn read_mcp_message_detailed<R: BufRead>(
    reader: &mut R,
) -> Result<Option<(Framing, String)>, FrameReadFailure> {
    loop {
        let line_res = read_raw_line_bounded(reader, MAX_MCP_MESSAGE_BYTES)
            .map_err(FrameReadFailure::Fatal)?;
        let Some(raw_res) = line_res else {
            return Ok(None);
        };
        let Ok(raw_bytes) = raw_res else {
            return Err(FrameReadFailure::RecoverableNdjson(
                "MCP NDJSON message exceeds 256 KiB limit".to_owned(),
            ));
        };

        let trimmed = trim_ascii_ws(&raw_bytes);
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed.first(), Some(b'{' | b'[')) {
            let text = String::from_utf8(trimmed.to_vec()).map_err(|_| {
                FrameReadFailure::RecoverableNdjson(
                    "MCP NDJSON line contains invalid UTF-8".to_owned(),
                )
            })?;
            return Ok(Some((Framing::Ndjson, text)));
        }

        if raw_bytes.len() > MAX_MCP_HEADER_LINE_BYTES {
            return Err(FrameReadFailure::Fatal(
                "MCP header line exceeds 8 KiB limit".to_owned(),
            ));
        }
        let first_hdr = String::from_utf8(trimmed.to_vec())
            .map_err(|_| FrameReadFailure::Fatal("invalid UTF-8 in MCP header".to_owned()))?;

        let mut content_length: Option<usize> = None;
        if let Some((k, v)) = first_hdr.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = Some(v.trim().parse::<usize>().map_err(|_| {
                    FrameReadFailure::Fatal(format!("invalid Content-Length header: '{first_hdr}'"))
                })?);
            }
        }

        let mut hdr_count = 1usize;
        loop {
            let next_hdr = read_raw_line_bounded(reader, MAX_MCP_HEADER_LINE_BYTES)
                .map_err(FrameReadFailure::Fatal)?;
            let Some(hdr_res) = next_hdr else {
                return Ok(None);
            };
            let hdr_bytes = hdr_res.map_err(|()| {
                FrameReadFailure::Fatal("MCP header line exceeds 8 KiB limit".to_owned())
            })?;
            if hdr_bytes == b"\r\n" || hdr_bytes == b"\n" {
                break;
            }
            hdr_count += 1;
            if hdr_count > 32 {
                return Err(FrameReadFailure::Fatal(
                    "too many MCP framing headers".to_owned(),
                ));
            }
            let hdr_str = String::from_utf8(trim_ascii_ws(&hdr_bytes).to_vec())
                .map_err(|_| FrameReadFailure::Fatal("invalid UTF-8 in MCP header".to_owned()))?;
            if let Some((k, v)) = hdr_str.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    if content_length.is_some() {
                        return Err(FrameReadFailure::Fatal(
                            "duplicate Content-Length header in MCP frame".to_owned(),
                        ));
                    }
                    content_length = Some(v.trim().parse::<usize>().map_err(|_| {
                        FrameReadFailure::Fatal(format!(
                            "invalid Content-Length header: '{hdr_str}'"
                        ))
                    })?);
                }
            }
        }

        let len = content_length
            .ok_or_else(|| FrameReadFailure::Fatal("missing Content-Length header".to_owned()))?;
        if len > MAX_MCP_MESSAGE_BYTES {
            return Err(FrameReadFailure::Fatal(format!(
                "MCP Content-Length {len} exceeds 256 KiB limit"
            )));
        }
        let mut body = vec![0u8; len];
        reader.read_exact(&mut body).map_err(|e| {
            FrameReadFailure::Fatal(format!(
                "unexpected EOF reading MCP Content-Length body: {e}"
            ))
        })?;
        let text = String::from_utf8(body).map_err(|_| {
            FrameReadFailure::Fatal("MCP message body is not valid UTF-8".to_owned())
        })?;
        return Ok(Some((Framing::ContentLength, text)));
    }
}

#[cfg(test)]
fn read_mcp_message<R: BufRead>(reader: &mut R) -> Result<Option<(Framing, String)>, String> {
    read_mcp_message_detailed(reader).map_err(|e| match e {
        FrameReadFailure::RecoverableNdjson(m) | FrameReadFailure::Fatal(m) => m,
    })
}

fn write_mcp_message<W: Write>(
    writer: &mut W,
    framing: Framing,
    payload: &str,
) -> Result<(), String> {
    match framing {
        Framing::Ndjson => writer
            .write_all(payload.as_bytes())
            .and_then(|()| writer.write_all(b"\n"))
            .and_then(|()| writer.flush())
            .map_err(|e| format!("stdout write error: {e}")),
        Framing::ContentLength => {
            let frame = format!("Content-Length: {}\r\n\r\n{}", payload.len(), payload);
            writer
                .write_all(frame.as_bytes())
                .and_then(|()| writer.flush())
                .map_err(|e| format!("stdout write error: {e}"))
        }
    }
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

/// Scrubs any raw `sbt_<8hex>_<64hex>` Bearer token literals from outbound MCP tool text.
#[must_use]
pub fn scrub_mcp_secrets(input: &str) -> String {
    if !input.contains(TOKEN_PREFIX) {
        return input.to_owned();
    }
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let Some(rel) = input[cursor..].find(TOKEN_PREFIX) else {
            out.push_str(&input[cursor..]);
            break;
        };
        let pos = cursor + rel;
        out.push_str(&input[cursor..pos]);
        if pos + TOKEN_WIRE_LEN <= bytes.len() {
            let candidate = &bytes[pos..pos + TOKEN_WIRE_LEN];
            let valid_tok = candidate[12] == b'_'
                && candidate[4..12].iter().all(u8::is_ascii_hexdigit)
                && candidate[13..TOKEN_WIRE_LEN]
                    .iter()
                    .all(u8::is_ascii_hexdigit);
            if valid_tok {
                out.push_str(&input[pos..pos + 13]);
                out.push_str("[REDACTED]");
                cursor = pos + TOKEN_WIRE_LEN;
                continue;
            }
        }
        out.push_str(TOKEN_PREFIX);
        cursor = pos + TOKEN_PREFIX.len();
    }
    out
}

fn mcp_tool_result(text: &str, is_error: bool) -> String {
    let scrubbed = scrub_mcp_secrets(text);
    format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":{is_error}}}",
        json_escape_str(&scrubbed)
    )
}

fn tools_list_result_json() -> &'static str {
    r#"{"tools":[{"name":"saebyeok_status","description":"Query DAEHAN-SAEBYEOK local gateway health, loaded models, and Solace safety FSM status.","inputSchema":{"type":"object","properties":{},"additionalProperties":false}},{"name":"saebyeok_infer","description":"Run non-streaming inference against the local DAEHAN-SAEBYEOK OpenAI-compatible bridge.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"User prompt text"},"system":{"type":"string","description":"Optional system instruction"},"max_tokens":{"type":"integer","minimum":1,"maximum":16384,"default":256},"temperature":{"type":"number","minimum":0.0,"maximum":2.0,"default":0.0},"model":{"type":"string","description":"Optional model override"}},"required":["prompt"],"additionalProperties":false}},{"name":"saebyeok_ros2_state","description":"Read latest local ROS 2 telemetry snapshot (/v1/ros2/state, O_NOFOLLOW bounded reader).","inputSchema":{"type":"object","properties":{},"additionalProperties":false}},{"name":"saebyeok_solace_plan","description":"Generate a Solace desktop guidance or approval-gated action plan (fail-closed; defaults to GuideOnly).","inputSchema":{"type":"object","properties":{"goal":{"type":"string","description":"User goal description"},"mode":{"type":"string","enum":["GuideOnly","CoPilot","Autonomous"],"default":"GuideOnly"},"session_id":{"type":"string","default":"mcp-solace"},"motion_profile":{"type":"string","enum":["natural","fast","instant"],"default":"natural"},"monitors":{"type":"array","items":{"type":"object"}},"elements":{"type":"array","items":{"type":"object"}}},"required":["goal"],"additionalProperties":false}},{"name":"saebyeok_solace_cancel","description":"Preempt active Solace planning/actuation in <10 ms and emit ReleaseAll.","inputSchema":{"type":"object","properties":{"reason":{"type":"string","default":"mcp_cancel"}},"additionalProperties":false}},{"name":"saebyeok_solace_rollback","description":"Reset Solace FSM to Idle and dispatch ReleaseAll rollback hook.","inputSchema":{"type":"object","properties":{"session_id":{"type":"string","default":"mcp-solace"}},"additionalProperties":false}},{"name":"saebyeok_models_manage","description":"List, unload, or hot-swap allowlisted models on the local DAEHAN-SAEBYEOK bridge.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["list","unload","swap"]},"model_id":{"type":"string","description":"Allowlisted model identifier in model_pin.toml (preferred for swap)"},"model_dir":{"type":"string","description":"Legacy model directory fallback when running unpinned local dev"}},"required":["action"],"additionalProperties":false}}]}"#
}

fn raw_or_string_json(body: &str) -> String {
    if parse_json(body).is_ok() {
        body.to_owned()
    } else {
        json_escape_str(body)
    }
}

fn exec_tool_call(
    bridge: &LocalBridgeClient,
    name: &str,
    args: Option<&JsonValue>,
) -> Result<(String, bool), String> {
    let normalized = name
        .strip_prefix(LEGACY_MCP_TOOL_PREFIX)
        .map(|rest| format!("saebyeok_{rest}"));
    let effective_name = normalized.as_deref().unwrap_or(name);
    match effective_name {
        "saebyeok_status" => {
            let (health_ok, health) =
                match bridge.request_json("GET", "/v1/health", None, Duration::from_secs(5)) {
                    Ok((code, body)) => (
                        code < 400,
                        format!(
                            "{{\"http_status\":{code},\"body\":{}}}",
                            raw_or_string_json(&body)
                        ),
                    ),
                    Err(e) => (false, format!("{{\"error\":{}}}", json_escape_str(&e))),
                };
            let (models_ok, models) =
                match bridge.request_json("GET", "/v1/models", None, Duration::from_secs(5)) {
                    Ok((code, body)) => (
                        code < 400,
                        format!(
                            "{{\"http_status\":{code},\"body\":{}}}",
                            raw_or_string_json(&body)
                        ),
                    ),
                    Err(e) => (false, format!("{{\"error\":{}}}", json_escape_str(&e))),
                };
            #[cfg(feature = "desktop-motor")]
            let solace =
                match bridge.request_json("GET", "/v1/solace/status", None, Duration::from_secs(5))
                {
                    Ok((code, body)) => format!(
                        "{{\"http_status\":{code},\"body\":{}}}",
                        raw_or_string_json(&body)
                    ),
                    Err(e) => format!("{{\"error\":{}}}", json_escape_str(&e)),
                };
            #[cfg(not(feature = "desktop-motor"))]
            let solace = "{\"disabled\":\"desktop-motor\"}".to_owned();
            let combined = format!(
                "{{\"bridge_url\":{},\"health\":{health},\"models\":{models},\"solace\":{solace}}}",
                json_escape_str(bridge.base_url())
            );
            let is_err = !health_ok || !models_ok;
            Ok((combined, is_err))
        }
        "saebyeok_ros2_state" => {
            match bridge.request_json("GET", "/v1/ros2/state", None, Duration::from_secs(5)) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "saebyeok_infer" => {
            let prompt = args
                .and_then(|a| a.get("prompt"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "saebyeok_infer requires non-empty 'prompt' string".to_owned())?;
            let system = args
                .and_then(|a| a.get("system"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty());
            let max_tokens = args
                .and_then(|a| a.get("max_tokens"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(256)
                .clamp(1, 16_384);
            let temperature = args
                .and_then(|a| a.get("temperature"))
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0);
            if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
                return Err("saebyeok_infer 'temperature' must be finite in 0.0..=2.0".to_owned());
            }
            let model_field = args
                .and_then(|a| a.get("model"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|m| format!("\"model\":{},", json_escape_str(m)))
                .unwrap_or_default();

            let mut msgs = Vec::new();
            if let Some(sys) = system {
                msgs.push(format!(
                    "{{\"role\":\"system\",\"content\":{}}}",
                    json_escape_str(sys)
                ));
            }
            msgs.push(format!(
                "{{\"role\":\"user\",\"content\":{}}}",
                json_escape_str(prompt)
            ));
            let payload = format!(
                "{{{model_field}\"messages\":[{}],\"max_tokens\":{max_tokens},\"temperature\":{temperature},\"stream\":false}}",
                msgs.join(",")
            );
            match bridge.request_json(
                "POST",
                "/v1/chat/completions",
                Some(&payload),
                Duration::from_secs(120),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "saebyeok_solace_plan" => {
            let goal = args
                .and_then(|a| a.get("goal"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "saebyeok_solace_plan requires non-empty 'goal' string".to_owned()
                })?;
            let mode = args
                .and_then(|a| a.get("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("GuideOnly");
            if !matches!(mode, "GuideOnly" | "CoPilot" | "Autonomous") {
                return Err(format!(
                    "saebyeok_solace_plan rejected invalid mode '{mode}' (expected GuideOnly|CoPilot|Autonomous)"
                ));
            }
            let motion_profile = args
                .and_then(|a| a.get("motion_profile"))
                .and_then(JsonValue::as_str)
                .unwrap_or("natural");
            if !matches!(motion_profile, "natural" | "fast" | "instant") {
                return Err(format!(
                    "saebyeok_solace_plan rejected invalid motion_profile '{motion_profile}'"
                ));
            }
            let session_id = args
                .and_then(|a| a.get("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp-solace");
            let mut fields = vec![
                format!("\"session_id\":{}", json_escape_str(session_id)),
                format!("\"goal\":{}", json_escape_str(goal)),
                format!("\"mode\":{}", json_escape_str(mode)),
                format!("\"motion_profile\":{}", json_escape_str(motion_profile)),
            ];
            if let Some(monitors) = args.and_then(|a| a.get("monitors")) {
                if monitors.as_array().is_none() {
                    return Err("saebyeok_solace_plan 'monitors' must be an array".to_owned());
                }
                fields.push(format!("\"monitors\":{}", monitors.to_json_string()));
            }
            if let Some(elements) = args.and_then(|a| a.get("elements")) {
                if elements.as_array().is_none() {
                    return Err("saebyeok_solace_plan 'elements' must be an array".to_owned());
                }
                fields.push(format!("\"elements\":{}", elements.to_json_string()));
            }
            let payload = format!("{{{}}}", fields.join(","));
            match bridge.request_json(
                "POST",
                "/v1/solace/plan",
                Some(&payload),
                Duration::from_secs(120),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "saebyeok_solace_cancel" => {
            let reason = args
                .and_then(|a| a.get("reason"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp_cancel");
            let payload = format!("{{\"reason\":{}}}", json_escape_str(reason));
            match bridge.request_json(
                "POST",
                "/v1/solace/cancel",
                Some(&payload),
                Duration::from_secs(5),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "saebyeok_solace_rollback" => {
            let session_id = args
                .and_then(|a| a.get("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp-solace");
            let payload = format!("{{\"session_id\":{}}}", json_escape_str(session_id));
            match bridge.request_json(
                "POST",
                "/v1/solace/rollback",
                Some(&payload),
                Duration::from_secs(5),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "saebyeok_models_manage" => {
            let action = args
                .and_then(|a| a.get("action"))
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    "saebyeok_models_manage requires 'action' (list|unload|swap)".to_owned()
                })?;
            match action {
                "list" => {
                    match bridge.request_json("GET", "/v1/models", None, Duration::from_secs(5)) {
                        Ok((code, body)) => Ok((body, code >= 400)),
                        Err(e) => Ok((e, true)),
                    }
                }
                "unload" => match bridge.request_json(
                    "POST",
                    "/v1/runtime/unload",
                    Some("{}"),
                    Duration::from_secs(30),
                ) {
                    Ok((code, body)) => Ok((body, code >= 400)),
                    Err(e) => Ok((e, true)),
                },
                "swap" => {
                    let model_id = args
                        .and_then(|a| a.get("model_id"))
                        .and_then(JsonValue::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let model_dir = args
                        .and_then(|a| a.get("model_dir"))
                        .and_then(JsonValue::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty());

                    let payload = if let Some(id) = model_id {
                        if id.contains("..")
                            || id.contains('/')
                            || id.contains('\\')
                            || id.bytes().any(|b| b <= 0x20 || b == 0x7F)
                        {
                            return Err(format!(
                                "saebyeok_models_manage rejected unsafe model_id '{id}'"
                            ));
                        }
                        format!("{{\"model_id\":{}}}", json_escape_str(id))
                    } else if let Some(dir) = model_dir {
                        if dir.contains("..") || dir.bytes().any(|b| b < 0x20 || b == 0x7F) {
                            return Err(
                                "saebyeok_models_manage rejected path traversal in 'model_dir'"
                                    .to_owned(),
                            );
                        }
                        format!("{{\"model_dir\":{}}}", json_escape_str(dir))
                    } else {
                        return Err(
                            "saebyeok_models_manage action='swap' requires non-empty 'model_id' (or 'model_dir')"
                                .to_owned(),
                        );
                    };

                    match bridge.request_json(
                        "POST",
                        "/v1/models/load",
                        Some(&payload),
                        Duration::from_secs(240),
                    ) {
                        Ok((code, body)) => Ok((body, code >= 400)),
                        Err(e) => Ok((e, true)),
                    }
                }
                other => Err(format!(
                    "saebyeok_models_manage invalid action '{other}' (expected list|unload|swap)"
                )),
            }
        }
        other => Err(format!("unknown MCP tool '{other}'")),
    }
}

fn dispatch_jsonrpc_request(raw: &str, bridge: &LocalBridgeClient) -> Option<String> {
    let root = match parse_json(raw) {
        Ok(v) => v,
        Err(e) => return Some(jsonrpc_err("null", -32700, &format!("Parse error: {e}"))),
    };
    let id_opt = root.get("id").map(JsonValue::to_json_string);
    let method = match root.get("method").and_then(JsonValue::as_str) {
        Some(m) => m,
        None => {
            let id_json = id_opt.as_deref().unwrap_or("null");
            return Some(jsonrpc_err(
                id_json,
                -32600,
                "Invalid Request: missing method",
            ));
        }
    };
    let params = root.get("params");

    if method == "notifications/initialized" || method.starts_with("notifications/") {
        if let Some(id_json) = id_opt {
            return Some(jsonrpc_ok(&id_json, "{}"));
        }
        return None;
    }

    let id_json = id_opt.as_deref().unwrap_or("null");
    let response = match method {
        "initialize" => {
            let init_payload = format!(
                "{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"saebyeokctl\",\"version\":{}}}}}",
                json_escape_str(env!("CARGO_PKG_VERSION"))
            );
            jsonrpc_ok(id_json, &init_payload)
        }
        "ping" => jsonrpc_ok(id_json, "{}"),
        "tools/list" => jsonrpc_ok(id_json, tools_list_result_json()),
        "tools/call" => {
            let tool_name = match params.and_then(|p| p.get("name")).and_then(JsonValue::as_str) {
                Some(n) => n,
                None => {
                    return Some(jsonrpc_err(id_json, -32602, "tools/call missing params.name"))
                }
            };
            let tool_args = params.and_then(|p| p.get("arguments"));
            match exec_tool_call(bridge, tool_name, tool_args) {
                Ok((text, is_error)) => jsonrpc_ok(id_json, &mcp_tool_result(&text, is_error)),
                Err(msg) => jsonrpc_err(id_json, -32602, &msg),
            }
        }
        _ => jsonrpc_err(id_json, -32601, &format!("Method not found: {method}")),
    };
    Some(response)
}

/// Runs the MCP JSON-RPC 2.0 loop, recovering cleanly from malformed NDJSON lines without
/// terminating the stdio server process.
pub fn run_mcp_stdio_loop<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    bridge: &LocalBridgeClient,
) -> Result<(), String> {
    loop {
        match read_mcp_message_detailed(reader) {
            Ok(Some((framing, body))) => {
                if let Some(reply) = dispatch_jsonrpc_request(&body, bridge) {
                    write_mcp_message(writer, framing, &reply)?;
                }
            }
            Ok(None) => break,
            Err(FrameReadFailure::RecoverableNdjson(msg)) => {
                let err_reply = jsonrpc_err("null", -32700, &msg);
                write_mcp_message(writer, Framing::Ndjson, &err_reply)?;
            }
            Err(FrameReadFailure::Fatal(msg)) => return Err(msg),
        }
    }
    Ok(())
}

/// Entrypoint for `saebyeokctl mcp-serve [--bridge-url http://127.0.0.1:18080] [--token-file <0600 PATH>]`.
pub fn cmd_mcp_serve(args: &[String]) -> Result<(), String> {
    let mut bridge_url = DEFAULT_BRIDGE_URL.to_owned();
    let mut token_file: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bridge-url" | "--endpoint" => {
                i += 1;
                bridge_url = args
                    .get(i)
                    .ok_or("--bridge-url requires an http://127.0.0.1:<port> URL")?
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
                    "plaintext token flag on CLI argv is forbidden; use --token-file <0600 PATH> or SAEBYEOK_API_KEY env"
                        .to_owned(),
                );
            }
            "--help" | "-h" => {
                println!(
                    "Usage: saebyeokctl mcp-serve [--bridge-url {DEFAULT_BRIDGE_URL}] [--token-file <0600 PATH>]\n\
                     Pure-Rust MCP JSON-RPC 2.0 stdio server exposing 7 local DAEHAN-SAEBYEOK tools."
                );
                return Ok(());
            }
            other => return Err(format!("unknown mcp-serve option '{other}'")),
        }
        i += 1;
    }

    let token = resolve_acp_bearer_token(token_file.as_deref())?;
    let bridge = LocalBridgeClient::from_url(&bridge_url)?.with_bearer_token(token);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    run_mcp_stdio_loop(&mut reader, &mut writer, &bridge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn bridge_url_enforces_strict_loopback_ssrf_guard() {
        assert_eq!(DEFAULT_BRIDGE_URL, "http://127.0.0.1:18080");
        assert_eq!(MAX_MCP_MESSAGE_BYTES, 262_144);
        assert!(LocalBridgeClient::from_url(DEFAULT_BRIDGE_URL).is_ok());
        assert!(LocalBridgeClient::from_url("http://localhost:18080/").is_ok());
        assert!(LocalBridgeClient::from_url("http://[::1]:18080").is_ok());

        assert!(LocalBridgeClient::from_url("http://169.254.169.254/latest").is_err());
        assert!(LocalBridgeClient::from_url("http://192.168.1.10:18080").is_err());
        assert!(LocalBridgeClient::from_url("http://example.com:18080").is_err());
        assert!(LocalBridgeClient::from_url("https://127.0.0.1:18080").is_err());
        assert!(LocalBridgeClient::from_url("http://127.0.0.1@evil.com:18080").is_err());
    }

    #[test]
    fn mcp_enforces_256kib_cap_and_chunked_overflow_guard() {
        let valid_chunked = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked_body(valid_chunked).unwrap(), b"hello world");

        let overflow_hex = b"ffffffffffffffff\r\nabc\r\n";
        assert!(decode_chunked_body(overflow_hex).is_err());
        let near_max_hex = format!("{:x}\r\na\r\n", usize::MAX - 1);
        assert!(decode_chunked_body(near_max_hex.as_bytes()).is_err());

        let oversized_cl = format!("Content-Length: {}\r\n\r\n{{}}", MAX_MCP_MESSAGE_BYTES + 1);
        let mut r_cl = BufReader::new(Cursor::new(oversized_cl.into_bytes()));
        assert!(read_mcp_message(&mut r_cl).is_err());

        let dup_cl = b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}";
        let mut r_dup = BufReader::new(Cursor::new(&dup_cl[..]));
        assert!(read_mcp_message(&mut r_dup).is_err());

        let huge_ndjson = format!("{{\"pad\":\"{}\"}}\n", "x".repeat(MAX_MCP_MESSAGE_BYTES + 16));
        let mut r_nd = BufReader::new(Cursor::new(huge_ndjson.into_bytes()));
        assert!(read_mcp_message(&mut r_nd).is_err());
    }

    #[test]
    fn mcp_reads_16kib_korean_ndjson_across_8kib_boundary_and_recovers_from_bad_line() {
        let bridge = LocalBridgeClient::from_url("http://127.0.0.1:1").unwrap();
        // 6,000 Korean hangul chars = 18,000 UTF-8 bytes -> guaranteed to cross 8192/8193 byte boundaries!
        let korean_text = "새벽한글검증".repeat(1000);
        let valid_large = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"ping\",\"params\":{{\"note\":{}}}}}\n",
            json_escape_str(&korean_text)
        );
        assert!(valid_large.len() > 18_000);

        let stream_in = format!(
            "{{corrupted_json_line\n{valid_large}{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{{}}}}\n"
        );
        // Force small 1024-byte BufReader buffer so 3-byte UTF-8 boundaries are split repeatedly!
        let mut r = BufReader::with_capacity(1024, Cursor::new(stream_in.into_bytes()));
        let mut out = Vec::new();
        run_mcp_stdio_loop(&mut r, &mut out, &bridge).expect("korean + recovery loop");
        let out_str = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 3, "got: {out_str}");
        assert!(lines[0].contains("-32700"));
        let ping_v = parse_json(lines[1]).unwrap();
        assert_eq!(ping_v.get("id").and_then(JsonValue::as_u64), Some(42));
        let list_v = parse_json(lines[2]).unwrap();
        assert_eq!(
            list_v
                .get("result")
                .and_then(|r| r.get("tools"))
                .and_then(JsonValue::as_array)
                .map(|a| a.len()),
            Some(7)
        );
    }

    #[test]
    fn mcp_stdio_handles_ndjson_and_content_length_framing_and_scrubs_secrets() {
        let bridge = LocalBridgeClient::from_url("http://127.0.0.1:1").unwrap();
        let ndjson_in = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":\"p1\",\"method\":\"ping\"}\n"
        );
        let mut r = BufReader::new(Cursor::new(ndjson_in.as_bytes()));
        let mut out = Vec::new();
        run_mcp_stdio_loop(&mut r, &mut out, &bridge).expect("ndjson loop");
        let out_str = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 3, "notification must not emit a response: {out_str}");
        let v1 = parse_json(lines[0]).unwrap();
        assert_eq!(
            v1.get("result")
                .and_then(|r| r.get("serverInfo"))
                .and_then(|s| s.get("version"))
                .and_then(JsonValue::as_str),
            Some(env!("CARGO_PKG_VERSION"))
        );

        let body = r#"{"jsonrpc":"2.0","id":7,"method":"initialize","params":{}}"#;
        let framed = format!("Content-Length: {}\r\n\r\n{}", body.len(), body);
        let mut r2 = BufReader::new(Cursor::new(framed.as_bytes()));
        let mut out2 = Vec::new();
        run_mcp_stdio_loop(&mut r2, &mut out2, &bridge).expect("content-length loop");
        let out2_str = String::from_utf8(out2).unwrap();
        assert!(out2_str.starts_with("Content-Length: "));

        // Secret scrubbing without hardcoded literal in source
        let runtime_tok = format!("{}a1b2c3d4_{}", TOKEN_PREFIX, "f".repeat(64));
        let scrubbed = scrub_mcp_secrets(&format!("leak={runtime_tok} ok"));
        assert!(!scrubbed.contains(&"f".repeat(32)));
        assert!(scrubbed.contains("[REDACTED]"));
    }

    #[test]
    fn solace_plan_and_models_manage_fail_closed_on_invalid_args() {
        let bridge = LocalBridgeClient::from_url("http://127.0.0.1:1").unwrap();
        let bad_mode = parse_json(r#"{"goal":"test","mode":"UnsafeMode"}"#).unwrap();
        assert!(exec_tool_call(&bridge, "saebyeok_solace_plan", Some(&bad_mode)).is_err());

        let missing_dir = parse_json(r#"{"action":"swap"}"#).unwrap();
        assert!(exec_tool_call(&bridge, "saebyeok_models_manage", Some(&missing_dir)).is_err());

        let traversal = parse_json(r#"{"action":"swap","model_id":"../etc"}"#).unwrap();
        assert!(exec_tool_call(&bridge, "saebyeok_models_manage", Some(&traversal)).is_err());
    }
}
