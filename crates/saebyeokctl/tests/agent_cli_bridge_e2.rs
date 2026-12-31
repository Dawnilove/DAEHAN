#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! End-to-end `E2` integration tests for Antigravity / Claude Code / Codex CLI pathways:
//! - `POST /v1/messages` (Anthropic Messages API non-streaming + per-token SSE streaming)
//! - `POST /v1/responses` (OpenAI Responses API non-streaming + per-token SSE streaming)
//! - `saebyeokctl mcp-serve` (NDJSON & `Content-Length` framing, `initialize`, `tools/list` = 7 tools,
//!   `tools/call` `saebyeok_status` & `saebyeok_infer` against live loopback `serve-openai`)
//! - `saebyeokctl connect all --dry-run` and `--apply --home-dir <temp>` (preserves existing keys/TOML,
//!   creates `.bak` backups, 100% idempotent on repeat `--apply`)

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use saebyeok_core::{json_escape_str, parse_json, JsonValue};
use saebyeokctl::agent_connect::LEGACY_CLI_BIN_FLAG;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Option<Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

struct MockServerGuard {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Drop for MockServerGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_saebyeokctl")
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("saebyeokctl_agent_cli_e2_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn spawn_mock_openai_upstream(tokens: Vec<String>) -> (SocketAddr, MockServerGuard) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
    let addr = listener.local_addr().expect("local_addr");
    listener
        .set_nonblocking(true)
        .expect("set_nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let mut content_len = 0usize;
                    let mut line = String::new();
                    loop {
                        line.clear();
                        if reader.read_line(&mut line).unwrap_or(0) == 0
                            || line == "\r\n"
                            || line == "\n"
                        {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    let mut body_bytes = vec![0u8; content_len];
                    if content_len > 0 {
                        let _ = reader.read_exact(&mut body_bytes);
                    }
                    let body_str = String::from_utf8_lossy(&body_bytes);

                    if req_line.starts_with("GET /v1/models") {
                        let resp_body =
                            r#"{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model"}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    } else if body_str.contains("\"stream\":true") {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        for tok in &tokens {
                            let ev = format!(
                                "data: {{\"id\":\"up-1\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen4-35b-a3b\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                json_escape_str(tok)
                            );
                            let _ = stream.write_all(ev.as_bytes());
                            let _ = stream.flush();
                        }
                        let done = "data: {\"id\":\"up-1\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                        let _ = stream.write_all(done.as_bytes());
                        let _ = stream.flush();
                    } else {
                        let full = tokens.join("");
                        let resp_body = format!(
                            "{{\"id\":\"up-nonstream\",\"object\":\"chat.completion\",\"model\":\"qwen4-35b-a3b\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":7,\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                            json_escape_str(&full),
                            tokens.len(),
                            7 + tokens.len()
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    (
        addr,
        MockServerGuard {
            stop,
            handle: Some(handle),
        },
    )
}

fn spawn_bridge_server(mock_addr: SocketAddr) -> (String, ChildGuard) {
    let mut child = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--backend",
            "openai",
            "--openai-endpoint",
            &format!("http://{mock_addr}"),
            "--openai-model",
            "qwen4-35b-a3b",
            "--sim",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn saebyeokctl serve-openai");

    let stdout = child.stdout.take().expect("stdout");
    let guard = ChildGuard(Some(child));
    let mut reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    reader
        .read_line(&mut ready_line)
        .expect("read serve-openai ready line");
    let listen_addr = ready_line
        .split("http://")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .expect("parse listening host:port")
        .to_owned();
    (listen_addr, guard)
}

fn http_request(addr: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect bridge");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let body_str = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    stream.write_all(req.as_bytes()).expect("write req");
    stream.flush().expect("flush req");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read resp");
    let (head, body_part) = raw
        .split_once("\r\n\r\n")
        .expect("HTTP response must contain header/body separator");
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("valid HTTP status code");
    (status, head.to_owned(), body_part.to_owned())
}

#[test]
fn anthropic_messages_and_openai_responses_non_stream_and_sse() {
    let (mock_addr, _mock_guard) =
        spawn_mock_openai_upstream(vec!["Hello ".to_owned(), "SAEBYEOK".to_owned(), "!".to_owned()]);
    let (listen_addr, _srv_guard) = spawn_bridge_server(mock_addr);

    // 1. POST /v1/messages (non-streaming)
    let anthropic_req = r#"{
        "model": "qwen4-35b-a3b",
        "system": [{"type": "text", "text": "System prompt"}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Greet"}]}],
        "max_tokens": 64,
        "stream": false
    }"#;
    let (code, _, body) = http_request(&listen_addr, "POST", "/v1/messages", Some(anthropic_req));
    assert_eq!(code, 200, "anthropic non-stream body: {body}");
    let v = parse_json(&body).expect("parse anthropic message");
    assert_eq!(v.get("type").and_then(JsonValue::as_str), Some("message"));
    assert_eq!(v.get("role").and_then(JsonValue::as_str), Some("assistant"));
    assert_eq!(v.get("stop_reason").and_then(JsonValue::as_str), Some("end_turn"));
    assert_eq!(
        v.get("content")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|b| b.get("text"))
            .and_then(JsonValue::as_str),
        Some("Hello SAEBYEOK!")
    );

    // 2. POST /v1/messages (SSE streaming)
    let anthropic_sse_req = r#"{
        "model": "qwen4-35b-a3b",
        "system": "System string",
        "messages": [{"role": "user", "content": "Stream greet"}],
        "max_tokens": 64,
        "stream": true
    }"#;
    let (scode, shead, sbody) =
        http_request(&listen_addr, "POST", "/v1/messages", Some(anthropic_sse_req));
    assert_eq!(scode, 200);
    assert!(shead.contains("text/event-stream"), "head: {shead}");
    assert!(sbody.contains("event: message_start"), "sbody: {sbody}");
    assert!(sbody.contains("event: content_block_start"), "sbody: {sbody}");
    assert!(sbody.contains("\"type\":\"text_delta\",\"text\":\"Hello \""), "sbody: {sbody}");
    assert!(sbody.contains("\"type\":\"text_delta\",\"text\":\"SAEBYEOK\""), "sbody: {sbody}");
    assert!(sbody.contains("event: content_block_stop"), "sbody: {sbody}");
    assert!(sbody.contains("event: message_delta"), "sbody: {sbody}");
    assert!(sbody.contains("event: message_stop"), "sbody: {sbody}");

    // 3. POST /v1/responses (non-streaming)
    let responses_req = r#"{
        "model": "qwen4-35b-a3b",
        "instructions": "Be terse",
        "input": "Say hi",
        "max_output_tokens": 64,
        "stream": false
    }"#;
    let (rcode, _, rbody) = http_request(&listen_addr, "POST", "/v1/responses", Some(responses_req));
    assert_eq!(rcode, 200, "responses non-stream body: {rbody}");
    let rv = parse_json(&rbody).expect("parse responses json");
    assert_eq!(rv.get("object").and_then(JsonValue::as_str), Some("response"));
    assert_eq!(rv.get("status").and_then(JsonValue::as_str), Some("completed"));
    assert_eq!(
        rv.get("output_text").and_then(JsonValue::as_str),
        Some("Hello SAEBYEOK!")
    );
    assert_eq!(
        rv.get("output")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|c| c.first())
            .and_then(|p| p.get("type"))
            .and_then(JsonValue::as_str),
        Some("output_text")
    );

    // 4. POST /v1/responses (SSE streaming)
    let responses_sse_req = r#"{
        "model": "qwen4-35b-a3b",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Stream hi"}]}],
        "max_output_tokens": 64,
        "stream": true
    }"#;
    let (rscode, rshead, rsbody) =
        http_request(&listen_addr, "POST", "/v1/responses", Some(responses_sse_req));
    assert_eq!(rscode, 200);
    assert!(rshead.contains("text/event-stream"), "rshead: {rshead}");
    assert!(rsbody.contains("event: response.created"), "rsbody: {rsbody}");
    assert!(rsbody.contains("event: response.output_text.delta"), "rsbody: {rsbody}");
    assert!(rsbody.contains("\"delta\":\"Hello \""), "rsbody: {rsbody}");
    assert!(rsbody.contains("event: response.output_text.done"), "rsbody: {rsbody}");
    assert!(rsbody.contains("event: response.completed"), "rsbody: {rsbody}");

    // Unauthenticated /v1/shutdown is removed -> 404 Not Found (ChildGuard cleans up process)
    let (sd_code, _, _) = http_request(&listen_addr, "POST", "/v1/shutdown", None);
    assert_eq!(sd_code, 404);
}

#[test]
fn mcp_serve_ndjson_and_content_length_tools_over_live_bridge() {
    let (mock_addr, _mock_guard) =
        spawn_mock_openai_upstream(vec!["Bridge ".to_owned(), "OK".to_owned()]);
    let (listen_addr, _srv_guard) = spawn_bridge_server(mock_addr);
    let bridge_url = format!("http://{listen_addr}");

    // Part A: NDJSON stdio session (`initialize`, `notifications/initialized`, `tools/list`, `saebyeok_status`, `saebyeok_infer`)
    let mut mcp = Command::new(bin_path())
        .args(["mcp-serve", "--bridge-url", &bridge_url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn saebyeokctl mcp-serve ndjson");

    {
        let mut stdin = mcp.stdin.take().expect("mcp stdin");
        let msgs = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"saebyeok_status\",\"arguments\":{}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"saebyeok_infer\",\"arguments\":{\"prompt\":\"ping\",\"max_tokens\":16}}}\n"
        );
        stdin.write_all(msgs.as_bytes()).expect("write ndjson");
        stdin.flush().expect("flush ndjson");
    }

    let output = mcp.wait_with_output().expect("wait mcp ndjson");
    assert!(
        output.status.success(),
        "mcp-serve ndjson failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout_str.lines().collect();
    assert_eq!(lines.len(), 4, "expected 4 NDJSON responses, got: {stdout_str}");

    let init_v = parse_json(lines[0]).expect("parse init");
    assert_eq!(
        init_v
            .get("result")
            .and_then(|r| r.get("serverInfo"))
            .and_then(|s| s.get("name"))
            .and_then(JsonValue::as_str),
        Some("saebyeokctl")
    );

    let list_v = parse_json(lines[1]).expect("parse tools/list");
    assert_eq!(
        list_v
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(JsonValue::as_array)
            .map(|a| a.len()),
        Some(7),
        "tools/list must expose 7 tools (including saebyeok_ros2_state)"
    );

    let status_v = parse_json(lines[2]).expect("parse saebyeok_status");
    assert_eq!(
        status_v.get("result").and_then(|r| r.get("isError")),
        Some(&JsonValue::Bool(false))
    );
    let status_text = status_v
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("text"))
        .and_then(JsonValue::as_str)
        .expect("status text");
    assert!(status_text.contains("\"status\":\"ok\""), "status_text: {status_text}");
    assert!(status_text.contains("qwen4-35b-a3b"), "status_text: {status_text}");

    let infer_v = parse_json(lines[3]).expect("parse saebyeok_infer");
    assert_eq!(
        infer_v.get("result").and_then(|r| r.get("isError")),
        Some(&JsonValue::Bool(false))
    );
    let infer_text = infer_v
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|c| c.get("text"))
        .and_then(JsonValue::as_str)
        .expect("infer text");
    assert!(infer_text.contains("Bridge OK"), "infer_text: {infer_text}");

    // Part B: LSP Content-Length framing session
    let mut mcp_cl = Command::new(bin_path())
        .args(["mcp-serve", "--bridge-url", &bridge_url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn saebyeokctl mcp-serve content-length");

    {
        let mut stdin = mcp_cl.stdin.take().expect("mcp_cl stdin");
        let req1 = r#"{"jsonrpc":"2.0","id":10,"method":"initialize","params":{}}"#;
        let req2 = r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"saebyeok_status","arguments":{}}}"#;
        let framed = format!(
            "Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}",
            req1.len(),
            req1,
            req2.len(),
            req2
        );
        stdin.write_all(framed.as_bytes()).expect("write framed");
        stdin.flush().expect("flush framed");
    }

    let out_cl = mcp_cl.wait_with_output().expect("wait mcp_cl");
    assert!(
        out_cl.status.success(),
        "mcp-serve content-length failed: {}",
        String::from_utf8_lossy(&out_cl.stderr)
    );
    let cl_str = String::from_utf8_lossy(&out_cl.stdout);
    assert!(cl_str.starts_with("Content-Length: "), "cl_str: {cl_str}");
    assert!(cl_str.contains("\"id\":10"), "cl_str: {cl_str}");
    assert!(cl_str.contains("\"id\":11"), "cl_str: {cl_str}");
    assert!(cl_str.contains("qwen4-35b-a3b"), "cl_str: {cl_str}");

    let (sd_code, _, _) = http_request(&listen_addr, "POST", "/v1/shutdown", None);
    assert_eq!(sd_code, 404);
}

#[test]
fn connect_all_dry_run_and_apply_preserves_existing_configs_and_is_idempotent() {
    let temp_home = temp_test_dir("connect_home");
    let _dir_guard = TempDirGuard(temp_home.clone());

    // Pre-seed existing Antigravity, Claude Code, and Codex user configs inside temp_home ONLY
    let ag_path = temp_home
        .join(".gemini")
        .join("antigravity")
        .join("mcp_config.json");
    fs::create_dir_all(ag_path.parent().unwrap()).expect("mkdir ag");
    let orig_ag = "{\n  \"customFlag\": true,\n  \"mcpServers\": {\n    \"obsidian\": {\"command\": \"obs\", \"args\": []}\n  }\n}\n";
    fs::write(&ag_path, orig_ag).expect("write orig ag");

    let claude_path = temp_home.join(".claude.json");
    let orig_claude = "{\n  \"numStartups\": 99,\n  \"mcpServers\": {\n    \"deja\": {\"command\": \"deja\", \"args\": [\"mcp\"]}\n  }\n}\n";
    fs::write(&claude_path, orig_claude).expect("write orig claude");

    let codex_path = temp_home.join(".codex").join("config.toml");
    fs::create_dir_all(codex_path.parent().unwrap()).expect("mkdir codex");
    let orig_codex = "model = \"gpt-5\"\n\n[tui]\nanimations = false\n";
    fs::write(&codex_path, orig_codex).expect("write orig codex");

    // 1. Default --dry-run MUST NOT mutate any file or create .bak (also check legacy flag compat)
    let legacy_dry = Command::new(bin_path())
        .args([
            "connect",
            "all",
            "--dry-run",
            LEGACY_CLI_BIN_FLAG,
            "/usr/local/bin/saebyeokctl",
            "--home-dir",
            temp_home.to_str().unwrap(),
        ])
        .output()
        .expect("run connect --dry-run with legacy flag");
    assert!(legacy_dry.status.success());

    let dry_out = Command::new(bin_path())
        .args([
            "connect",
            "all",
            "--dry-run",
            "--endpoint",
            "http://127.0.0.1:18080",
            "--model",
            "qwen4-35b-a3b",
            "--saebyeokctl-bin",
            "/usr/local/bin/saebyeokctl",
            "--home-dir",
            temp_home.to_str().unwrap(),
        ])
        .output()
        .expect("run connect --dry-run");
    assert!(
        dry_out.status.success(),
        "dry-run failed: {}",
        String::from_utf8_lossy(&dry_out.stderr)
    );
    let dry_stdout = String::from_utf8_lossy(&dry_out.stdout);
    assert!(dry_stdout.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:18080"));
    assert!(dry_stdout.contains("ANTHROPIC_API_KEY=\"$ANTHROPIC_API_KEY\""));
    assert_eq!(fs::read_to_string(&ag_path).unwrap(), orig_ag);
    assert_eq!(fs::read_to_string(&claude_path).unwrap(), orig_claude);
    assert_eq!(fs::read_to_string(&codex_path).unwrap(), orig_codex);
    assert!(!temp_home.join(".claude.json.bak").exists());

    // 2. First --apply: preserves existing keys/TOML and creates .bak backups
    let apply1 = Command::new(bin_path())
        .args([
            "connect",
            "all",
            "--apply",
            "--endpoint",
            "http://127.0.0.1:18080",
            "--model",
            "qwen4-35b-a3b",
            "--saebyeokctl-bin",
            "/usr/local/bin/saebyeokctl",
            "--home-dir",
            temp_home.to_str().unwrap(),
        ])
        .output()
        .expect("run connect --apply 1");
    assert!(
        apply1.status.success(),
        "apply 1 failed: {}",
        String::from_utf8_lossy(&apply1.stderr)
    );

    // Verify backups exist and match original content
    let ag_bak = temp_home
        .join(".gemini")
        .join("antigravity")
        .join("mcp_config.json.bak");
    let claude_bak = temp_home.join(".claude.json.bak");
    let codex_bak = temp_home.join(".codex").join("config.toml.bak");
    assert_eq!(fs::read_to_string(&ag_bak).unwrap(), orig_ag);
    assert_eq!(fs::read_to_string(&claude_bak).unwrap(), orig_claude);
    assert_eq!(fs::read_to_string(&codex_bak).unwrap(), orig_codex);

    // Verify merged contents preserve existing keys and add saebyeok
    let ag_after_1 = fs::read_to_string(&ag_path).unwrap();
    let ag_json = parse_json(&ag_after_1).expect("parse ag json");
    assert_eq!(ag_json.get("customFlag"), Some(&JsonValue::Bool(true)));
    assert!(ag_json.get("mcpServers").unwrap().get("obsidian").is_some());
    assert_eq!(
        ag_json
            .get("mcpServers")
            .unwrap()
            .get("saebyeok")
            .unwrap()
            .get("command")
            .and_then(JsonValue::as_str),
        Some("/usr/local/bin/saebyeokctl")
    );

    let claude_after_1 = fs::read_to_string(&claude_path).unwrap();
    let claude_json = parse_json(&claude_after_1).expect("parse claude json");
    assert_eq!(claude_json.get("numStartups").and_then(JsonValue::as_u64), Some(99));
    assert!(claude_json.get("mcpServers").unwrap().get("deja").is_some());
    assert!(claude_json.get("mcpServers").unwrap().get("saebyeok").is_some());

    let codex_after_1 = fs::read_to_string(&codex_path).unwrap();
    assert!(codex_after_1.contains("model = \"gpt-5\""));
    assert!(codex_after_1.contains("[tui]\nanimations = false"));
    assert!(codex_after_1.contains("# BEGIN SAEBYEOK MANAGED"));
    assert!(codex_after_1.contains("wire_api = \"responses\""));
    assert!(codex_after_1.contains("[profiles.saebyeok]"));
    assert!(codex_after_1.contains("[mcp_servers.saebyeok]"));
    assert!(codex_after_1.contains("# END SAEBYEOK MANAGED"));

    // 3. Second --apply MUST be 100% idempotent
    let apply2 = Command::new(bin_path())
        .args([
            "connect",
            "all",
            "--apply",
            "--endpoint",
            "http://127.0.0.1:18080",
            "--model",
            "qwen4-35b-a3b",
            "--saebyeokctl-bin",
            "/usr/local/bin/saebyeokctl",
            "--home-dir",
            temp_home.to_str().unwrap(),
        ])
        .output()
        .expect("run connect --apply 2");
    assert!(
        apply2.status.success(),
        "apply 2 failed: {}",
        String::from_utf8_lossy(&apply2.stderr)
    );
    assert_eq!(fs::read_to_string(&ag_path).unwrap(), ag_after_1);
    assert_eq!(fs::read_to_string(&claude_path).unwrap(), claude_after_1);
    assert_eq!(fs::read_to_string(&codex_path).unwrap(), codex_after_1);
    // Original .bak must still hold the untouched pre-connect files
    assert_eq!(fs::read_to_string(&claude_bak).unwrap(), orig_claude);
}
