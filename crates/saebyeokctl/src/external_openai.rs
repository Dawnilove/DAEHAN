// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust loopback-only HTTP/1.1 `InferenceBackendPort` adapter (`#![forbid(unsafe_code)]`,
//! `0` external crates) isolated strictly inside Layer-4 `saebyeokctl` so resident `saebyeokd`
//! preserves a `0 std::net` compute air gap (`docs/ETHOS.md` Clause 11 / `docs/INVARIANTS.md` Clause 19).

use core::fmt;
use std::collections::BTreeMap;
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv6Addr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use saebyeok_core::{
    json_escape_str, parse_json, parse_structured_tool_calls, BackendCapabilities,
    BackendChatMessage, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendKind, BackendToolCall, InferenceBackendPort, JsonValue,
    ModelDescriptor, StreamTokenChunk, WORKSPACE_VERSION,
};

/// Default environment variable consulted by [`ExternalOpenAiBackend`] for an optional Bearer key.
pub const DEFAULT_OPENAI_API_KEY_ENV: &str = "SAEBYEOK_OPENAI_API_KEY";

/// Legacy environment variable fallback consulted when [`DEFAULT_OPENAI_API_KEY_ENV`] is unset.
pub const LEGACY_OPENAI_API_KEY_ENV: &str = "DAEHAN_OPENAI_API_KEY";

/// Strict HTTP DoS defense caps for [`ExternalOpenAiBackend`].
const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADER_COUNT: usize = 128;
const MAX_HTTP_TOTAL_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Selectable backend mode for `saebyeokctl serve-openai` (Layer-4 gateway only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DaemonBackendMode {
    #[default]
    Native,
    ExternalOpenAi,
}

impl DaemonBackendMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "saebyeok" | "daehan" => Ok(Self::Native),
            "openai" | "external" | "ollama" => Ok(Self::ExternalOpenAi),
            other => Err(format!(
                "invalid --backend '{other}' (expected 'native' or 'openai')"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::ExternalOpenAi => "openai",
        }
    }
}

/// Configuration for [`ExternalOpenAiBackend`].
///
/// Rule 3 (Secrets): `api_key_env` holds ONLY the environment variable *name* (default
/// `SAEBYEOK_OPENAI_API_KEY`); secret values are never stored, serialized, or logged.
#[derive(Debug, Clone)]
pub struct ExternalOpenAiConfig {
    pub endpoint: String,
    pub default_model: String,
    pub api_key_env: String,
    pub timeout: Duration,
}

impl ExternalOpenAiConfig {
    #[must_use]
    pub fn new(endpoint: impl Into<String>, default_model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            default_model: default_model.into(),
            api_key_env: DEFAULT_OPENAI_API_KEY_ENV.to_owned(),
            timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedHttpEndpoint {
    host: String,
    port: u16,
    base_path: String,
}

fn is_loopback_endpoint_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Some(ipv6_inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return ipv6_inner
            .parse::<Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

impl ParsedHttpEndpoint {
    fn parse(raw_url: &str) -> Result<Self, BackendError> {
        let trimmed = raw_url.trim().trim_end_matches('/');
        let rest = if let Some(r) = trimmed.strip_prefix("http://") {
            r
        } else if trimmed.starts_with("https://") {
            return Err(BackendError::InvalidRequest(
                "ExternalOpenAiBackend pure-Rust stdlib TCP supports http:// loopback endpoints (use a local TLS proxy for https://)".to_owned(),
            ));
        } else {
            trimmed
        };

        let (host_port, raw_path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if host_port.is_empty() {
            return Err(BackendError::InvalidRequest(
                "empty host in OpenAI endpoint URL".to_owned(),
            ));
        }
        if host_port
            .bytes()
            .any(|b| b.is_ascii_control() || matches!(b, b'@' | b'?' | b'#' | b'\\' | b' '))
        {
            return Err(BackendError::InvalidRequest(format!(
                "invalid authority characters in OpenAI endpoint URL '{raw_url}'"
            )));
        }

        let (host, port) = if host_port.starts_with('[') {
            let bracket_end = host_port.find(']').ok_or_else(|| {
                BackendError::InvalidRequest(format!("unclosed IPv6 bracket in '{raw_url}'"))
            })?;
            let h = host_port[..=bracket_end].to_owned();
            let after = &host_port[bracket_end + 1..];
            let p = if after.is_empty() {
                80
            } else if let Some(p_str) = after.strip_prefix(':') {
                p_str.parse::<u16>().map_err(|_| {
                    BackendError::InvalidRequest(format!("invalid port in '{raw_url}'"))
                })?
            } else {
                return Err(BackendError::InvalidRequest(format!(
                    "unexpected trailing authority characters in '{raw_url}'"
                )));
            };
            (h, p)
        } else if let Some(colon) = host_port.rfind(':') {
            let h = host_port[..colon].to_owned();
            let p = host_port[colon + 1..].parse::<u16>().map_err(|_| {
                BackendError::InvalidRequest(format!("invalid port in '{raw_url}'"))
            })?;
            (h, p)
        } else {
            (host_port.to_owned(), 80)
        };

        // Permanently block non-loopback / cloud / LAN upstream hosts.
        if !is_loopback_endpoint_host(&host) {
            return Err(BackendError::InvalidRequest(format!(
                "non-loopback upstream endpoint permanently forbidden: '{raw_url}' (only 127.0.0.1, [::1], and localhost are permitted)"
            )));
        }

        // Anti-self-loop guard: block targeting the local saebyeokctl gateway's own listening port.
        if let Some(self_bind) = env::var("SAEBYEOK_GATEWAY_BIND_ADDR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                env::var("DAEHAN_GATEWAY_BIND_ADDR")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            })
        {
            if let Some(self_port) = self_bind
                .trim()
                .rsplit(':')
                .next()
                .and_then(|p| p.parse::<u16>().ok())
            {
                if self_port == port {
                    return Err(BackendError::InvalidRequest(format!(
                        "self-loop upstream endpoint forbidden: '{raw_url}' targets local gateway port {port}"
                    )));
                }
            }
        }

        let base_path = raw_path
            .trim_end_matches('/')
            .strip_suffix("/v1")
            .unwrap_or(raw_path.trim_end_matches('/'))
            .to_owned();

        Ok(Self {
            host,
            port,
            base_path,
        })
    }

    fn path_for(&self, api_path: &str) -> String {
        if self.base_path.is_empty() {
            api_path.to_owned()
        } else {
            format!("{}{api_path}", self.base_path)
        }
    }

    fn host_header(&self) -> String {
        if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

#[derive(Debug)]
struct HttpResponse {
    status_code: u16,
    body: String,
    retry_after_ms: Option<u64>,
}

/// Pure-Rust loopback HTTP/1.1 `InferenceBackendPort` adapter for `Ollama`, `llama-server`,
/// or local companion servers (`0` `unsafe`, `0` external crates).
pub struct ExternalOpenAiBackend {
    endpoint: ParsedHttpEndpoint,
    config: ExternalOpenAiConfig,
}

impl fmt::Debug for ExternalOpenAiBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalOpenAiBackend")
            .field("host", &self.endpoint.host)
            .field("port", &self.endpoint.port)
            .field("default_model", &self.config.default_model)
            .field("api_key_env", &self.config.api_key_env)
            .finish()
    }
}

impl ExternalOpenAiBackend {
    pub fn new(config: ExternalOpenAiConfig) -> Result<Self, BackendError> {
        let endpoint = ParsedHttpEndpoint::parse(&config.endpoint)?;
        Ok(Self { endpoint, config })
    }

    #[must_use]
    pub fn default_model(&self) -> &str {
        &self.config.default_model
    }

    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.config.endpoint
    }

    fn optional_api_key(&self) -> Option<String> {
        let env_name = self.config.api_key_env.trim();
        if env_name.is_empty() {
            return None;
        }
        let primary = env::var(env_name)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty());
        if primary.is_some() {
            return primary;
        }
        if env_name == DEFAULT_OPENAI_API_KEY_ENV {
            return env::var(LEGACY_OPENAI_API_KEY_ENV)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty());
        }
        None
    }

    fn format_messages_json(messages: &[BackendChatMessage]) -> Vec<String> {
        let mut msgs_json = Vec::with_capacity(messages.len());
        for m in messages {
            let mut obj = format!(
                "{{\"role\":{},\"content\":{}",
                json_escape_str(m.role.as_str()),
                json_escape_str(&m.content),
            );
            if let Some(ref name) = m.name {
                obj.push_str(",\"name\":");
                obj.push_str(&json_escape_str(name));
            }
            if let Some(ref tc_id) = m.tool_call_id {
                obj.push_str(",\"tool_call_id\":");
                obj.push_str(&json_escape_str(tc_id));
            }
            obj.push('}');
            msgs_json.push(obj);
        }
        msgs_json
    }

    fn http_request(
        &self,
        method: &str,
        api_path: &str,
        json_body: Option<&str>,
        timeout: Duration,
    ) -> Result<HttpResponse, BackendError> {
        let addr_str = format!("{}:{}", self.endpoint.host, self.endpoint.port);
        let sock_addr = addr_str
            .to_socket_addrs()
            .map_err(|e| {
                BackendError::BackendUnavailable(format!("DNS/address resolve '{addr_str}': {e}"))
            })?
            .find(|addr| addr.ip().is_loopback())
            .ok_or_else(|| {
                BackendError::InvalidRequest(format!(
                    "non-loopback resolved socket address forbidden for '{addr_str}'"
                ))
            })?;

        let mut stream = TcpStream::connect_timeout(&sock_addr, timeout).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut {
                BackendError::Timeout {
                    elapsed_ms: timeout.as_millis() as u64,
                }
            } else {
                BackendError::BackendUnavailable(format!("TCP connect '{addr_str}' failed: {e}"))
            }
        })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let path = self.endpoint.path_for(api_path);
        let body_bytes = json_body.map(str::as_bytes).unwrap_or(&[]);

        let mut req_head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: saebyeokctl/{WORKSPACE_VERSION}\r\nAccept: application/json\r\nConnection: close\r\n",
            self.endpoint.host_header(),
        );
        if json_body.is_some() {
            req_head.push_str("Content-Type: application/json\r\n");
            req_head.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
        }
        if let Some(key) = self.optional_api_key() {
            req_head.push_str("Authorization: Bearer ");
            req_head.push_str(&key);
            req_head.push_str("\r\n");
        }
        req_head.push_str("\r\n");

        stream.write_all(req_head.as_bytes()).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP write header failed: {e}"))
        })?;
        if !body_bytes.is_empty() {
            stream.write_all(body_bytes).map_err(|e| {
                BackendError::BackendUnavailable(format!("HTTP write body failed: {e}"))
            })?;
        }
        let _ = stream.flush();

        let mut reader = BufReader::new(stream);
        parse_http_response(&mut reader, timeout)
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    timeout: Option<Duration>,
    context: &str,
) -> Result<(usize, String), BackendError> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|e| {
            if let Some(t) = timeout {
                if e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::WouldBlock
                {
                    return BackendError::Timeout {
                        elapsed_ms: t.as_millis() as u64,
                    };
                }
            }
            BackendError::BackendUnavailable(format!("{context}: {e}"))
        })?;
    if n > max_bytes {
        return Err(BackendError::InferenceFailed(format!(
            "{context}: line exceeds {max_bytes} B limit"
        )));
    }
    let line = String::from_utf8(buf).map_err(|_| {
        BackendError::InferenceFailed(format!("{context}: line is not valid UTF-8"))
    })?;
    Ok((n, line))
}

fn parse_http_response<R: BufRead>(
    reader: &mut R,
    timeout: Duration,
) -> Result<HttpResponse, BackendError> {
    let (status_n, status_line) = read_bounded_line(
        reader,
        MAX_HTTP_HEADER_LINE_BYTES,
        Some(timeout),
        "HTTP read status failed",
    )?;
    if status_n == 0 {
        return Err(BackendError::InferenceFailed(
            "malformed HTTP status line: empty response".to_owned(),
        ));
    }

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            BackendError::InferenceFailed(format!(
                "malformed HTTP status line: '{}'",
                status_line.trim()
            ))
        })?;

    let mut content_length: Option<usize> = None;
    let mut saw_transfer_encoding = false;
    let mut is_chunked = false;
    let mut retry_after_ms: Option<u64> = None;
    let mut header_count: usize = 0;
    let mut total_header_bytes: usize = status_n;
    if total_header_bytes > MAX_HTTP_TOTAL_HEADER_BYTES {
        return Err(BackendError::InferenceFailed(format!(
            "HTTP response headers exceed {MAX_HTTP_TOTAL_HEADER_BYTES} B limit"
        )));
    }

    loop {
        let (n, line) = read_bounded_line(
            reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            Some(timeout),
            "HTTP read header line failed",
        )?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_count = header_count.saturating_add(1);
        if header_count > MAX_HTTP_HEADER_COUNT {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP response header count exceeds {MAX_HTTP_HEADER_COUNT} limit"
            )));
        }
        total_header_bytes = total_header_bytes.saturating_add(n);
        if total_header_bytes > MAX_HTTP_TOTAL_HEADER_BYTES {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP response total headers exceed {MAX_HTTP_TOTAL_HEADER_BYTES} B limit"
            )));
        }
        if let Some((k, v)) = line.split_once(':') {
            let k_low = k.trim().to_ascii_lowercase();
            let v_trim = v.trim();
            match k_low.as_str() {
                "content-length" => {
                    if saw_transfer_encoding {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked: simultaneous Transfer-Encoding and Content-Length headers".to_owned(),
                        ));
                    }
                    if content_length.is_some() {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked: duplicate Content-Length headers".to_owned(),
                        ));
                    }
                    let parsed_len = v_trim.parse::<usize>().map_err(|_| {
                        BackendError::InferenceFailed(format!(
                            "invalid HTTP Content-Length header '{v_trim}'"
                        ))
                    })?;
                    if parsed_len > MAX_HTTP_BODY_BYTES {
                        return Err(BackendError::InferenceFailed(format!(
                            "HTTP Content-Length {parsed_len} B exceeds {MAX_HTTP_BODY_BYTES} B limit"
                        )));
                    }
                    content_length = Some(parsed_len);
                }
                "transfer-encoding" => {
                    if content_length.is_some() {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked: simultaneous Content-Length and Transfer-Encoding headers".to_owned(),
                        ));
                    }
                    saw_transfer_encoding = true;
                    if v_trim
                        .split(',')
                        .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
                    {
                        is_chunked = true;
                    }
                }
                "retry-after" => {
                    if let Ok(secs) = v_trim.parse::<u64>() {
                        retry_after_ms = Some(secs.saturating_mul(1000));
                    }
                }
                _ => {}
            }
        }
    }

    if saw_transfer_encoding && content_length.is_some() {
        return Err(BackendError::InferenceFailed(
            "HTTP response smuggling blocked: simultaneous Content-Length and Transfer-Encoding headers".to_owned(),
        ));
    }
    if saw_transfer_encoding && !is_chunked {
        return Err(BackendError::InferenceFailed(
            "unsupported HTTP Transfer-Encoding (only chunked is permitted)".to_owned(),
        ));
    }

    let raw_body = if is_chunked {
        read_chunked_body(reader, timeout)?
    } else if let Some(len) = content_length {
        if len > MAX_HTTP_BODY_BYTES {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP Content-Length {len} B exceeds {MAX_HTTP_BODY_BYTES} B limit"
            )));
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP read body ({len} B) failed: {e}"))
        })?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take((MAX_HTTP_BODY_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| {
                BackendError::BackendUnavailable(format!("HTTP read body to EOF failed: {e}"))
            })?;
        if buf.len() > MAX_HTTP_BODY_BYTES {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP response body exceeds {MAX_HTTP_BODY_BYTES} B limit"
            )));
        }
        buf
    };

    let body = String::from_utf8(raw_body).map_err(|_| {
        BackendError::InferenceFailed("HTTP response body is not valid UTF-8".to_owned())
    })?;

    Ok(HttpResponse {
        status_code,
        body,
        retry_after_ms,
    })
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    timeout: Duration,
) -> Result<Vec<u8>, BackendError> {
    let mut out = Vec::new();
    loop {
        let (n, size_line) = read_bounded_line(
            reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            Some(timeout),
            "HTTP chunked size read failed",
        )?;
        if n == 0 {
            break;
        }
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
            BackendError::InferenceFailed(format!("invalid HTTP chunk size '{hex_part}'"))
        })?;
        if chunk_len == 0 {
            let mut trailer_count: usize = 0;
            let mut trailer_bytes: usize = 0;
            loop {
                let (tn, trailer) = read_bounded_line(
                    reader,
                    MAX_HTTP_HEADER_LINE_BYTES,
                    Some(timeout),
                    "HTTP chunked trailer read failed",
                )?;
                if tn == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
                trailer_count = trailer_count.saturating_add(1);
                trailer_bytes = trailer_bytes.saturating_add(tn);
                if trailer_count > MAX_HTTP_HEADER_COUNT
                    || trailer_bytes > MAX_HTTP_TOTAL_HEADER_BYTES
                {
                    return Err(BackendError::InferenceFailed(
                        "HTTP chunked trailers exceed header limits".to_owned(),
                    ));
                }
            }
            break;
        }
        if !out
            .len()
            .checked_add(chunk_len)
            .is_some_and(|total| total <= MAX_HTTP_BODY_BYTES)
        {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP chunked body exceeds {MAX_HTTP_BODY_BYTES} B limit"
            )));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0u8);
        reader.read_exact(&mut out[start..]).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP chunked payload read failed: {e}"))
        })?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP chunked CRLF read failed: {e}"))
        })?;
        if crlf != *b"\r\n" {
            return Err(BackendError::InferenceFailed(
                "malformed HTTP chunked body: missing trailing CRLF".to_owned(),
            ));
        }
    }
    Ok(out)
}

fn map_http_error(resp: &HttpResponse, requested_model: &str) -> BackendError {
    let preview: String = resp.body.chars().take(240).collect();
    match resp.status_code {
        404 => BackendError::ModelNotFound(requested_model.to_owned()),
        429 => BackendError::RateLimited {
            retry_after_ms: resp.retry_after_ms.unwrap_or(1000),
        },
        400 | 422 => BackendError::InvalidRequest(format!("HTTP {}: {preview}", resp.status_code)),
        401 | 403 => BackendError::BackendUnavailable(format!(
            "HTTP {} authentication/authorization rejected",
            resp.status_code
        )),
        500..=599 => {
            BackendError::BackendUnavailable(format!("HTTP {}: {preview}", resp.status_code))
        }
        other => BackendError::InferenceFailed(format!("HTTP {other}: {preview}")),
    }
}

impl InferenceBackendPort for ExternalOpenAiBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::ExternalOpenAi
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        let resp = self.http_request("GET", "/v1/models", None, self.config.timeout)?;
        if !(200..300).contains(&resp.status_code) {
            return Err(map_http_error(&resp, &self.config.default_model));
        }
        let parsed = parse_json(&resp.body)
            .map_err(|e| BackendError::InferenceFailed(format!("invalid /v1/models JSON: {e}")))?;
        let mut models = Vec::new();
        if let Some(arr) = parsed.get("data").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                    models.push(ModelDescriptor {
                        id: id.to_owned(),
                        display_name: id.to_owned(),
                        backend: BackendKind::ExternalOpenAi,
                        arch_spec: None,
                        capabilities: self.capabilities(),
                        quantization_label: "external-openai".to_owned(),
                    });
                }
            }
        }
        if models.is_empty() && !self.config.default_model.is_empty() {
            models.push(ModelDescriptor {
                id: self.config.default_model.clone(),
                display_name: self.config.default_model.clone(),
                backend: BackendKind::ExternalOpenAi,
                arch_spec: None,
                capabilities: self.capabilities(),
                quantization_label: "external-openai".to_owned(),
            });
        }
        Ok(models)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_speculative: false,
            supports_ple: false,
            max_context_tokens: 131_072,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        req.validate()?;
        let t0 = Instant::now();
        let target_model = if req.model_id == "default" || req.model_id.trim().is_empty() {
            self.config.default_model.as_str()
        } else {
            req.model_id.as_str()
        };

        let msgs_json = Self::format_messages_json(&req.messages);
        let mut payload = format!(
            "{{\"model\":{},\"messages\":[{}],\"max_tokens\":{},\"temperature\":{:.6},\"top_p\":{:.6},\"stream\":false",
            json_escape_str(target_model),
            msgs_json.join(","),
            req.max_tokens,
            req.temperature,
            req.top_p,
        );
        if !req.stop_sequences.is_empty() {
            let stops: Vec<String> = req
                .stop_sequences
                .iter()
                .map(|s| json_escape_str(s))
                .collect();
            payload.push_str(",\"stop\":[");
            payload.push_str(&stops.join(","));
            payload.push(']');
        }
        if !req.tools.is_empty() {
            let tools_json: Vec<String> = req
                .tools
                .iter()
                .map(|t| {
                    let params = if t.parameters_json.trim().is_empty() {
                        "{}"
                    } else {
                        t.parameters_json.trim()
                    };
                    format!(
                        "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{params}}}}}",
                        json_escape_str(&t.name),
                        json_escape_str(&t.description),
                    )
                })
                .collect();
            payload.push_str(",\"tools\":[");
            payload.push_str(&tools_json.join(","));
            payload.push(']');
        }
        if let Some(seed) = req.seed {
            payload.push_str(&format!(",\"seed\":{seed}"));
        }
        payload.push('}');

        let resp = self.http_request(
            "POST",
            "/v1/chat/completions",
            Some(&payload),
            self.config.timeout,
        )?;
        if !(200..300).contains(&resp.status_code) {
            return Err(map_http_error(&resp, target_model));
        }

        let parsed = parse_json(&resp.body).map_err(|e| {
            BackendError::InferenceFailed(format!("invalid /v1/chat/completions JSON: {e}"))
        })?;
        let choice0 = parsed
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|arr| arr.first())
            .ok_or_else(|| {
                BackendError::InferenceFailed("OpenAI response missing choices[0]".to_owned())
            })?;
        let msg0 = choice0.get("message");
        let content = msg0
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg0
            .and_then(|m| m.get("tool_calls"))
            .and_then(JsonValue::as_array)
        {
            for (idx, tc) in arr.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(JsonValue::as_str)
                    .map_or_else(|| format!("call_ext_{idx}"), str::to_owned);
                let func = tc.get("function").unwrap_or(tc);
                let name = func
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned();
                let arguments_json = match func.get("arguments") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(other) => other.to_json_string(),
                    None => "{}".to_owned(),
                };
                if !name.is_empty() {
                    tool_calls.push(BackendToolCall {
                        id,
                        name,
                        arguments_json,
                    });
                }
            }
        }
        let finish_reason = match choice0.get("finish_reason").and_then(JsonValue::as_str) {
            Some("length") => BackendFinishReason::Length,
            Some("tool_calls") => BackendFinishReason::ToolCalls,
            _ if !tool_calls.is_empty() => BackendFinishReason::ToolCalls,
            _ => BackendFinishReason::Stop,
        };
        let prompt_tokens = parsed
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32;
        let completion_tokens = parsed
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(JsonValue::as_u64)
            .unwrap_or_else(|| content.split_whitespace().count() as u64)
            as u32;
        let model_id = parsed
            .get("model")
            .and_then(JsonValue::as_str)
            .unwrap_or(target_model)
            .to_owned();

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tokens_per_sec = (f64::from(completion_tokens)) * 1000.0 / elapsed_ms;

        Ok(BackendInferResponse {
            model_id,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
            tokens_per_sec,
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        req.validate()?;
        let t0 = Instant::now();
        let target_model = if req.model_id == "default" || req.model_id.trim().is_empty() {
            self.config.default_model.as_str()
        } else {
            req.model_id.as_str()
        };

        let msgs_json = Self::format_messages_json(&req.messages);
        let mut payload = format!(
            "{{\"model\":{},\"messages\":[{}],\"max_tokens\":{},\"temperature\":{:.6},\"top_p\":{:.6},\"stream\":true",
            json_escape_str(target_model),
            msgs_json.join(","),
            req.max_tokens,
            req.temperature,
            req.top_p,
        );
        if !req.stop_sequences.is_empty() {
            let stops: Vec<String> = req
                .stop_sequences
                .iter()
                .map(|s| json_escape_str(s))
                .collect();
            payload.push_str(",\"stop\":[");
            payload.push_str(&stops.join(","));
            payload.push(']');
        }
        if !req.tools.is_empty() {
            let tools_json: Vec<String> = req
                .tools
                .iter()
                .map(|t| {
                    let params = if t.parameters_json.trim().is_empty() {
                        "{}"
                    } else {
                        t.parameters_json.trim()
                    };
                    format!(
                        "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{params}}}}}",
                        json_escape_str(&t.name),
                        json_escape_str(&t.description),
                    )
                })
                .collect();
            payload.push_str(",\"tools\":[");
            payload.push_str(&tools_json.join(","));
            payload.push(']');
        }
        if let Some(seed) = req.seed {
            payload.push_str(&format!(",\"seed\":{seed}"));
        }
        payload.push('}');

        let addr_str = format!("{}:{}", self.endpoint.host, self.endpoint.port);
        let sock_addr = addr_str
            .to_socket_addrs()
            .map_err(|e| BackendError::BackendUnavailable(format!("DNS resolve '{addr_str}': {e}")))?
            .find(|addr| addr.ip().is_loopback())
            .ok_or_else(|| {
                BackendError::InvalidRequest(format!(
                    "non-loopback resolved socket address forbidden for '{addr_str}'"
                ))
            })?;
        let mut stream = TcpStream::connect_timeout(&sock_addr, self.config.timeout)
            .map_err(|e| BackendError::BackendUnavailable(format!("TCP connect '{addr_str}': {e}")))?;
        let _ = stream.set_read_timeout(Some(self.config.timeout));
        let _ = stream.set_write_timeout(Some(self.config.timeout));

        let path = self.endpoint.path_for("/v1/chat/completions");
        let body_bytes = payload.as_bytes();
        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: saebyeokctl/{WORKSPACE_VERSION}\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.endpoint.host_header(),
            body_bytes.len(),
        );
        if let Some(key) = self.optional_api_key() {
            req_head.push_str("Authorization: Bearer ");
            req_head.push_str(&key);
            req_head.push_str("\r\n");
        }
        req_head.push_str("\r\n");
        stream.write_all(req_head.as_bytes()).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP stream write header failed: {e}"))
        })?;
        stream.write_all(body_bytes).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP stream write body failed: {e}"))
        })?;
        let _ = stream.flush();

        let mut reader = BufReader::new(stream);
        let (status_n, status_line) = read_bounded_line(
            &mut reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            Some(self.config.timeout),
            "HTTP stream status",
        )?;
        if status_n == 0 {
            return Err(BackendError::InferenceFailed(
                "empty SSE HTTP response".to_owned(),
            ));
        }
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(500);

        let mut is_sse = false;
        let mut saw_content_length = false;
        let mut saw_transfer_encoding = false;
        let mut header_count = 0usize;
        loop {
            let (n, line) = read_bounded_line(
                &mut reader,
                MAX_HTTP_HEADER_LINE_BYTES,
                Some(self.config.timeout),
                "HTTP stream header",
            )?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            header_count += 1;
            if header_count > MAX_HTTP_HEADER_COUNT {
                return Err(BackendError::InferenceFailed(
                    "SSE headers exceeded cap".to_owned(),
                ));
            }
            if let Some((k, v)) = line.split_once(':') {
                let k_trim = k.trim();
                if k_trim.eq_ignore_ascii_case("content-type")
                    && v.to_ascii_lowercase().contains("text/event-stream")
                {
                    is_sse = true;
                } else if k_trim.eq_ignore_ascii_case("content-length") {
                    if saw_transfer_encoding || saw_content_length {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked in SSE headers".to_owned(),
                        ));
                    }
                    saw_content_length = true;
                } else if k_trim.eq_ignore_ascii_case("transfer-encoding") {
                    if saw_content_length {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked in SSE headers".to_owned(),
                        ));
                    }
                    saw_transfer_encoding = true;
                }
            }
        }
        if !(200..300).contains(&status_code) {
            return Err(BackendError::BackendUnavailable(format!(
                "HTTP {status_code} streaming request rejected"
            )));
        }
        if !is_sse {
            drop(reader);
            let mut resp = self.infer(req)?;
            let chunk = StreamTokenChunk {
                token_id: None,
                text_delta: resp.content.clone(),
                is_final: true,
                finish_reason: Some(resp.finish_reason.as_str().to_owned()),
                prompt_tokens: resp.prompt_tokens,
                completion_tokens: resp.completion_tokens,
            };
            if !on_chunk(&chunk) {
                resp.finish_reason = BackendFinishReason::Cancelled;
            }
            return Ok(resp);
        }

        let mut content = String::new();
        let mut completion_tokens = 0u32;
        let mut finish_reason = BackendFinishReason::Stop;
        let mut cancelled = false;
        let mut model_id = target_model.to_owned();
        let mut streamed_tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();

        loop {
            let (n, line) = read_bounded_line(
                &mut reader,
                64 * 1024,
                Some(self.config.timeout),
                "HTTP SSE line",
            )?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data:") {
                let payload_str = data.trim();
                if payload_str == "[DONE]" {
                    break;
                }
                if let Ok(val) = parse_json(payload_str) {
                    if let Some(m) = val.get("model").and_then(JsonValue::as_str) {
                        model_id = m.to_owned();
                    }
                    if let Some(c0) = val
                        .get("choices")
                        .and_then(JsonValue::as_array)
                        .and_then(|a| a.first())
                    {
                        if let Some(fr) = c0.get("finish_reason").and_then(JsonValue::as_str) {
                            finish_reason = match fr {
                                "length" => BackendFinishReason::Length,
                                "tool_calls" => BackendFinishReason::ToolCalls,
                                _ => BackendFinishReason::Stop,
                            };
                        }
                        if let Some(delta_obj) = c0.get("delta") {
                            if let Some(delta_txt) =
                                delta_obj.get("content").and_then(JsonValue::as_str)
                            {
                                if !delta_txt.is_empty() {
                                    content.push_str(delta_txt);
                                    completion_tokens = completion_tokens.saturating_add(1);
                                    let chunk = StreamTokenChunk {
                                        token_id: None,
                                        text_delta: delta_txt.to_owned(),
                                        is_final: false,
                                        finish_reason: None,
                                        prompt_tokens: 0,
                                        completion_tokens,
                                    };
                                    if !on_chunk(&chunk) {
                                        cancelled = true;
                                        finish_reason = BackendFinishReason::Cancelled;
                                        break;
                                    }
                                }
                            }
                            if let Some(tc_arr) =
                                delta_obj.get("tool_calls").and_then(JsonValue::as_array)
                            {
                                for (fallback_idx, item) in tc_arr.iter().enumerate() {
                                    let tc_idx = item
                                        .get("index")
                                        .and_then(JsonValue::as_i64)
                                        .and_then(|v| usize::try_from(v).ok())
                                        .unwrap_or(fallback_idx);
                                    let entry = streamed_tool_calls.entry(tc_idx).or_insert_with(
                                        || (format!("call_{tc_idx}"), String::new(), String::new()),
                                    );
                                    if let Some(id_s) = item.get("id").and_then(JsonValue::as_str)
                                    {
                                        if !id_s.is_empty() {
                                            entry.0 = id_s.to_owned();
                                        }
                                    }
                                    if let Some(fn_obj) = item.get("function") {
                                        if let Some(n_s) =
                                            fn_obj.get("name").and_then(JsonValue::as_str)
                                        {
                                            entry.1.push_str(n_s);
                                        }
                                        if let Some(a_s) =
                                            fn_obj.get("arguments").and_then(JsonValue::as_str)
                                        {
                                            entry.2.push_str(a_s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut tool_calls: Vec<BackendToolCall> = streamed_tool_calls
            .into_values()
            .filter(|(_, name, _)| !name.trim().is_empty())
            .map(|(id, name, args)| BackendToolCall {
                id,
                name,
                arguments_json: if args.trim().is_empty() {
                    "{}".to_owned()
                } else {
                    args
                },
            })
            .collect();
        if tool_calls.is_empty()
            && (!req.tools.is_empty()
                || content.contains("<tool_call>")
                || content.contains("<|tool_call|>"))
        {
            let (cleaned, parsed) = parse_structured_tool_calls(&content);
            if !parsed.is_empty() {
                content = cleaned;
                tool_calls = parsed;
            }
        }
        if !tool_calls.is_empty() && !cancelled {
            finish_reason = BackendFinishReason::ToolCalls;
        }
        if !cancelled {
            let final_chunk = StreamTokenChunk {
                token_id: None,
                text_delta: String::new(),
                is_final: true,
                finish_reason: Some(finish_reason.as_str().to_owned()),
                prompt_tokens: 0,
                completion_tokens,
            };
            let _ = on_chunk(&final_chunk);
        }
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tokens_per_sec = f64::from(completion_tokens) * 1000.0 / elapsed_ms;
        Ok(BackendInferResponse {
            model_id,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens: 0,
            completion_tokens,
            elapsed_ms,
            tokens_per_sec,
        })
    }

    fn health_check(&self) -> Result<(), BackendError> {
        let short_timeout = self.config.timeout.min(Duration::from_secs(5));
        let resp = self.http_request("GET", "/v1/models", None, short_timeout)?;
        if (200..300).contains(&resp.status_code) {
            Ok(())
        } else {
            Err(map_http_error(&resp, &self.config.default_model))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn http_response_rejects_oversized_header_line() {
        let big_val = "A".repeat(MAX_HTTP_HEADER_LINE_BYTES + 64);
        let raw = format!("HTTP/1.1 200 OK\r\nX-Big: {big_val}\r\n\r\n{{}}");
        let mut reader = BufReader::new(Cursor::new(raw.into_bytes()));
        let err = parse_http_response(&mut reader, Duration::from_secs(5))
            .expect_err("oversized header line must fail closed");
        assert!(
            matches!(err, BackendError::InferenceFailed(ref msg) if msg.contains("exceeds")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn http_response_rejects_oversized_header_count_and_total_bytes() {
        let mut raw = String::from("HTTP/1.1 200 OK\r\n");
        for i in 0..=MAX_HTTP_HEADER_COUNT {
            raw.push_str(&format!("X-H-{i}: v\r\n"));
        }
        raw.push_str("\r\n{}");
        let mut reader = BufReader::new(Cursor::new(raw.into_bytes()));
        assert!(parse_http_response(&mut reader, Duration::from_secs(5)).is_err());

        let mut raw_total = String::from("HTTP/1.1 200 OK\r\n");
        let line_val = "B".repeat(4000);
        for i in 0..20 {
            raw_total.push_str(&format!("X-T-{i}: {line_val}\r\n"));
        }
        raw_total.push_str("\r\n{}");
        let mut reader2 = BufReader::new(Cursor::new(raw_total.into_bytes()));
        assert!(parse_http_response(&mut reader2, Duration::from_secs(5)).is_err());
    }

    #[test]
    fn http_response_rejects_oversized_content_length_without_allocating() {
        let huge_len = MAX_HTTP_BODY_BYTES + 1;
        let raw = format!("HTTP/1.1 200 OK\r\nContent-Length: {huge_len}\r\n\r\n");
        let mut reader = BufReader::new(Cursor::new(raw.into_bytes()));
        let err = parse_http_response(&mut reader, Duration::from_secs(5))
            .expect_err("oversized Content-Length must fail closed before allocation");
        assert!(
            matches!(err, BackendError::InferenceFailed(ref msg) if msg.contains("Content-Length")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn http_response_rejects_oversized_chunked_body_without_allocating() {
        let raw = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1000001\r\n";
        let mut reader = BufReader::new(Cursor::new(raw.as_bytes()));
        let err = parse_http_response(&mut reader, Duration::from_secs(5))
            .expect_err("oversized chunked body must fail closed before allocation");
        assert!(
            matches!(err, BackendError::InferenceFailed(ref msg) if msg.contains("chunked body exceeds")),
            "unexpected error: {err:?}"
        );

        let half_plus = vec![b'x'; (MAX_HTTP_BODY_BYTES / 2) + 1];
        let mut cumulative = Vec::new();
        cumulative.extend_from_slice(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n");
        cumulative.extend_from_slice(format!("{:x}\r\n", half_plus.len()).as_bytes());
        cumulative.extend_from_slice(&half_plus);
        cumulative.extend_from_slice(b"\r\n");
        cumulative.extend_from_slice(format!("{:x}\r\n", half_plus.len()).as_bytes());
        let mut reader2 = BufReader::new(Cursor::new(cumulative));
        assert!(parse_http_response(&mut reader2, Duration::from_secs(5)).is_err());
    }

    #[test]
    fn http_response_parses_valid_content_length_and_chunked() {
        let raw = "HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
        let mut r1 = BufReader::new(Cursor::new(raw.as_bytes()));
        let ok1 = parse_http_response(&mut r1, Duration::from_secs(5)).expect("valid CL");
        assert_eq!(ok1.status_code, 200);
        assert_eq!(ok1.body, "{\"ok\":true}");

        let raw_chunked = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"ok\"\r\n6\r\n:true}\r\n0\r\n\r\n";
        let mut r2 = BufReader::new(Cursor::new(raw_chunked.as_bytes()));
        let ok2 = parse_http_response(&mut r2, Duration::from_secs(5)).expect("valid chunked");
        assert_eq!(ok2.status_code, 200);
        assert_eq!(ok2.body, "{\"ok\":true}");
    }

    #[test]
    fn external_openai_backend_blocks_non_loopback_urls() {
        for allowed in [
            "http://127.0.0.1:11434",
            "http://127.0.0.1:8081/v1",
            "http://localhost:11434/v1",
            "http://LOCALHOST:18080",
            "http://[::1]:11434/v1",
        ] {
            let cfg = ExternalOpenAiConfig::new(allowed, "local-model");
            assert!(
                ExternalOpenAiBackend::new(cfg).is_ok(),
                "loopback URL '{allowed}' should be permitted"
            );
        }

        for forbidden in [
            "http://api.openai.com/v1",
            "http://198.51.100.10:11434",
            "http://203.0.113.5:8000/v1",
            "http://8.8.8.8:80",
            "http://0.0.0.0:11434",
            "http://[::]:11434",
            "http://[2001:db8::1]:8080",
            "http://localhost.evil.example:11434",
            "http://127.0.0.1@evil.example:11434",
            "http://[::1]@evil.example:11434",
        ] {
            let cfg = ExternalOpenAiConfig::new(forbidden, "remote-model");
            let err = ExternalOpenAiBackend::new(cfg)
                .expect_err("non-loopback URL must be blocked fail-closed");
            assert!(
                matches!(err, BackendError::InvalidRequest(_)),
                "unexpected error for '{forbidden}': {err:?}"
            );
        }
    }

    #[test]
    fn http_response_rejects_cl_te_smuggling_and_malformed_chunk_crlf() {
        let cl_te =
            "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let mut r1 = BufReader::new(Cursor::new(cl_te.as_bytes()));
        let err1 = parse_http_response(&mut r1, Duration::from_secs(5))
            .expect_err("CL+TE response smuggling must fail closed");
        assert!(
            matches!(err1, BackendError::InferenceFailed(ref m) if m.contains("smuggling")),
            "unexpected CL+TE error: {err1:?}"
        );

        let te_cl =
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n0\r\n\r\n";
        let mut r2 = BufReader::new(Cursor::new(te_cl.as_bytes()));
        let err2 = parse_http_response(&mut r2, Duration::from_secs(5))
            .expect_err("TE+CL response smuggling must fail closed");
        assert!(
            matches!(err2, BackendError::InferenceFailed(ref m) if m.contains("smuggling")),
            "unexpected TE+CL error: {err2:?}"
        );

        let dup_cl = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}";
        let mut r3 = BufReader::new(Cursor::new(dup_cl.as_bytes()));
        assert!(parse_http_response(&mut r3, Duration::from_secs(5)).is_err());

        let bad_crlf =
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n";
        let mut r4 = BufReader::new(Cursor::new(bad_crlf.as_bytes()));
        assert!(parse_http_response(&mut r4, Duration::from_secs(5)).is_err());
    }
}
