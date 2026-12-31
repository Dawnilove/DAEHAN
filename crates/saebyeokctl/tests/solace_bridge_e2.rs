#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! End-to-end `E2` integration tests for `saebyeokctl serve-openai` `/v1/solace/*` bridge:
//! - `GET /v1/solace/status`
//! - `POST /v1/solace/plan` (`GuideOnly` hard actuation block; `CoPilot` digest + HMAC challenge)
//! - `POST /v1/solace/approve` (valid operator HMAC passes & releases ops; bad HMAC / tamper / replay -> `403`)
//! - `POST /v1/solace/cancel` (`Preempted` + `release_all: true` + `15 s` co-use `instant` profile)
//! - `POST /v1/solace/rollback` (clean reset to `Idle` + `ReleaseAll`)

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use saebyeok_contract::{parse_hex_16, parse_hex_32, to_hex_lower, PendingApproval};
use saebyeok_core::{json_escape_str, parse_json, JsonValue};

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
        .join(format!("saebyeokctl_solace_e2_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn spawn_mock_openai_sse_server(reply_content: String) -> (SocketAddr, MockServerGuard) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock openai");
    let addr = listener.local_addr().expect("mock local_addr");
    listener
        .set_nonblocking(true)
        .expect("mock set_nonblocking");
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
                    if content_len > 0 {
                        let mut body = vec![0u8; content_len];
                        let _ = reader.read_exact(&mut body);
                    }

                    if req_line.starts_with("GET /v1/models") {
                        let body = r#"{"object":"list","data":[{"id":"mock-solace","object":"model"}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    } else {
                        let chunk1 = format!(
                            "data: {{\"id\":\"mock-1\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-solace\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_escape_str(&reply_content)
                        );
                        let chunk2 = "data: {\"id\":\"mock-1\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-solace\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(chunk1.as_bytes());
                        let _ = stream.write_all(chunk2.as_bytes());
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

fn http_request(addr: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect solace server");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let body_str = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    stream.write_all(req.as_bytes()).expect("write http req");
    stream.flush().expect("flush http req");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read http resp");
    let (head, body_part) = raw
        .split_once("\r\n\r\n")
        .expect("HTTP response must have header/body separator");
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("valid HTTP status code");
    (status, body_part.to_owned())
}

#[test]
fn solace_bridge_e2_status_guide_copilot_hmac_approve_cancel_and_rollback() {
    let root = temp_test_dir("full_flow");
    let _dir_guard = TempDirGuard(root.clone());

    let key_bytes = [0x7Au8; 32];
    let key_path = root.join("operator_hmac.key");
    fs::write(&key_path, to_hex_lower(&key_bytes)).expect("write hmac key");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600))
            .expect("chmod 0600 hmac key");
    }

    // Mock LLM emits click + type_text tool calls
    let mock_reply = "요청하신 버튼을 누르고 텍스트를 입력합니다.\
<tool_call>{\"name\":\"solace_click\",\"arguments\":{\"mark_id\":1,\"x_px\":1400,\"y_px\":420,\"button\":1,\"tap_count\":1}}</tool_call>\
<tool_call>{\"name\":\"solace_type\",\"arguments\":{\"mark_id\":1,\"text_utf8\":\"display-ok\",\"password_field\":false}}</tool_call>";
    let (mock_addr, _mock_guard) = spawn_mock_openai_sse_server(mock_reply.to_owned());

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
            "mock-solace",
            "--hmac-key-file",
            key_path.to_str().unwrap(),
            "--sim",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn saebyeokctl serve-openai");

    let stdout = child.stdout.take().expect("stdout");
    let _child_guard = ChildGuard(Some(child));
    let mut out_reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    out_reader
        .read_line(&mut ready_line)
        .expect("read listening line");
    let listen_addr = ready_line
        .split("http://")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .expect("parse listening host:port")
        .to_owned();

    // 1. GET /v1/solace/status
    let (st_code, st_body) = http_request(&listen_addr, "GET", "/v1/solace/status", None);
    assert_eq!(st_code, 200, "status body: {st_body}");
    let st_json = parse_json(&st_body).expect("parse status");
    assert_eq!(st_json.get("state").and_then(JsonValue::as_str), Some("Idle"));
    assert_eq!(st_json.get("mode").and_then(JsonValue::as_str), Some("GuideOnly"));
    assert_eq!(st_json.get("model_id").and_then(JsonValue::as_str), Some("mock-solace"));

    // 2. POST /v1/solace/plan in GuideOnly -> hard blocks actuation (0 ops, Spotlight only)
    let guide_req = r#"{
        "session_id": "e2-sess",
        "goal": "디스플레이 설정 위치 안내해 줘",
        "mode": "GuideOnly",
        "motion_profile": "natural",
        "elements": [
            {"mark_id": 1, "app_name": "gnome-control-center", "role": "push button", "label": "디스플레이", "bounds": [1340, 400, 120, 40], "focused": false, "enabled": true, "is_password": false, "tainted": false}
        ]
    }"#;
    let (g_code, g_body) = http_request(&listen_addr, "POST", "/v1/solace/plan", Some(guide_req));
    assert_eq!(g_code, 200, "guide body: {g_body}");
    let g_json = parse_json(&g_body).expect("parse guide response");
    assert_eq!(g_json.get("state").and_then(JsonValue::as_str), Some("Guiding"));
    let g_plan = g_json.get("plan").expect("plan object");
    assert_eq!(g_plan.get("risk_tier").and_then(JsonValue::as_str), Some("ReadOnly"));
    assert_eq!(
        g_plan.get("bounded_gui_ops").and_then(JsonValue::as_array).unwrap().len(),
        0,
        "GuideOnly MUST emit 0 bounded_gui_ops"
    );
    assert_eq!(
        g_plan.get("desktop_exec_ops").and_then(JsonValue::as_array).unwrap().len(),
        0,
        "GuideOnly MUST emit 0 desktop_exec_ops"
    );
    assert!(
        !g_plan.get("overlay_ops").and_then(JsonValue::as_array).unwrap().is_empty(),
        "GuideOnly must emit Spotlight overlay guidance"
    );

    // 3. POST /v1/solace/plan in CoPilot -> returns AwaitingApproval challenge + wire-redacted ops
    let copilot_req = r#"{
        "session_id": "e2-sess",
        "goal": "디스플레이 버튼 클릭 및 입력",
        "mode": "CoPilot",
        "motion_profile": "natural",
        "elements": [
            {"mark_id": 1, "app_name": "gnome-control-center", "role": "push button", "label": "디스플레이", "bounds": [1340, 400, 120, 40], "focused": false, "enabled": true, "is_password": false, "tainted": false}
        ]
    }"#;
    let (c_code, c_body) = http_request(&listen_addr, "POST", "/v1/solace/plan", Some(copilot_req));
    assert_eq!(c_code, 200, "copilot body: {c_body}");
    let c_json = parse_json(&c_body).expect("parse copilot response");
    assert_eq!(c_json.get("state").and_then(JsonValue::as_str), Some("AwaitingApproval"));
    let c_plan = c_json.get("plan").expect("plan object");
    assert_eq!(
        c_plan.get("bounded_gui_ops").and_then(JsonValue::as_array).unwrap().len(),
        0,
        "AwaitingApproval MUST withhold bounded_gui_ops on wire"
    );
    assert_eq!(
        c_plan.get("desktop_exec_ops").and_then(JsonValue::as_array).unwrap().len(),
        0,
        "AwaitingApproval MUST withhold desktop_exec_ops on wire"
    );
    let nonce_hex = c_json
        .get("approval_nonce_hex")
        .and_then(JsonValue::as_str)
        .expect("approval_nonce_hex");
    let digest_hex = c_json
        .get("action_digest_hex")
        .and_then(JsonValue::as_str)
        .expect("action_digest_hex");
    let expires_ms = c_json
        .get("approval_expires_unix_ms")
        .and_then(JsonValue::as_u64)
        .expect("approval_expires_unix_ms");
    assert_eq!(nonce_hex.len(), 32);
    assert_eq!(digest_hex.len(), 64);

    // 4a. Forged HMAC -> 403 Forbidden
    let bad_approve = format!(
        "{{\"session_id\":\"e2-sess\",\"nonce_hex\":\"{nonce_hex}\",\"action_digest_hex\":\"{digest_hex}\",\"provided_hmac_hex\":\"{}\"}}",
        "ab".repeat(32)
    );
    let (bad_code, _) = http_request(&listen_addr, "POST", "/v1/solace/approve", Some(&bad_approve));
    assert_eq!(bad_code, 403, "forged HMAC must be rejected with 403");

    // 4b. Valid operator HMAC -> 200 OK releasing bounded_gui_ops + desktop_exec_ops
    let pending = PendingApproval {
        session_id: "e2-sess".to_owned(),
        challenge_nonce: parse_hex_16(nonce_hex).expect("nonce"),
        action_sha256: parse_hex_32(digest_hex).expect("digest"),
        expires_mono_ms: expires_ms,
        consumed: false,
    };
    let valid_hmac_hex = to_hex_lower(&pending.compute_hmac(&key_bytes));
    let ok_approve = format!(
        "{{\"session_id\":\"e2-sess\",\"nonce_hex\":\"{nonce_hex}\",\"action_digest_hex\":\"{digest_hex}\",\"provided_hmac_hex\":\"{valid_hmac_hex}\"}}"
    );
    let (ok_code, ok_body) = http_request(&listen_addr, "POST", "/v1/solace/approve", Some(&ok_approve));
    assert_eq!(ok_code, 200, "valid approve body: {ok_body}");
    let ok_json = parse_json(&ok_body).expect("parse approve response");
    assert_eq!(ok_json.get("state").and_then(JsonValue::as_str), Some("Executing"));
    assert_eq!(
        ok_json.get("simulated"),
        Some(&JsonValue::Bool(true)),
        "sim mode approve must honestly report simulated=true"
    );
    assert_eq!(
        ok_json.get("bounded_gui_ops").and_then(JsonValue::as_array).unwrap().len(),
        1
    );
    assert_eq!(
        ok_json.get("desktop_exec_ops").and_then(JsonValue::as_array).unwrap().len(),
        2
    );

    // 4c. Replay of same valid HMAC -> 403 Forbidden
    let (rep_code, _) = http_request(&listen_addr, "POST", "/v1/solace/approve", Some(&ok_approve));
    assert_eq!(rep_code, 403, "replayed nonce MUST be rejected with 403");

    // 5. POST /v1/solace/cancel -> Preempted + release_all: true + Instant co-use profile
    let (can_code, can_body) = http_request(
        &listen_addr,
        "POST",
        "/v1/solace/cancel",
        Some(r#"{"reason":"double_esc"}"#),
    );
    assert_eq!(can_code, 200, "cancel body: {can_body}");
    let can_json = parse_json(&can_body).expect("parse cancel");
    assert_eq!(can_json.get("state").and_then(JsonValue::as_str), Some("Preempted"));
    assert_eq!(can_json.get("release_all"), Some(&JsonValue::Bool(true)));

    let (st2_code, st2_body) = http_request(&listen_addr, "GET", "/v1/solace/status", None);
    assert_eq!(st2_code, 200);
    let st2_json = parse_json(&st2_body).expect("parse status after cancel");
    assert_eq!(
        st2_json.get("effective_motion_profile").and_then(JsonValue::as_str),
        Some("instant"),
        "human cancel must trigger 15s co-use Instant motion profile"
    );

    // 6. POST /v1/solace/rollback -> rolled_back: true, state: Idle
    let (rb_code, rb_body) = http_request(
        &listen_addr,
        "POST",
        "/v1/solace/rollback",
        Some(r#"{"session_id":"e2-sess"}"#),
    );
    assert_eq!(rb_code, 200, "rollback body: {rb_body}");
    let rb_json = parse_json(&rb_body).expect("parse rollback");
    assert_eq!(rb_json.get("rolled_back"), Some(&JsonValue::Bool(true)));
    assert_eq!(rb_json.get("state").and_then(JsonValue::as_str), Some("Idle"));

    // 7. Unauthenticated /v1/shutdown is removed -> 404 Not Found (ChildGuard cleans up server)
    let (sd_code, _) = http_request(&listen_addr, "POST", "/v1/shutdown", None);
    assert_eq!(sd_code, 404);

    // 8. Real mode (without --sim and without --gate-sock) MUST fail closed (503) on approve/rollback!
    let mut real_child = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--backend",
            "openai",
            "--openai-endpoint",
            &format!("http://{mock_addr}"),
            "--openai-model",
            "mock-solace",
            "--hmac-key-file",
            key_path.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn real-mode serve-openai");
    let real_stdout = real_child.stdout.take().expect("real stdout");
    let _real_guard = ChildGuard(Some(real_child));
    let mut real_reader = BufReader::new(real_stdout);
    let mut real_ready = String::new();
    real_reader.read_line(&mut real_ready).expect("read real ready");
    let real_addr = real_ready
        .split("http://")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .expect("parse real addr")
        .to_owned();

    let (rc_plan_code, rc_plan_body) =
        http_request(&real_addr, "POST", "/v1/solace/plan", Some(copilot_req));
    assert_eq!(rc_plan_code, 200);
    let rc_json = parse_json(&rc_plan_body).unwrap();
    let r_nonce = rc_json
        .get("approval_nonce_hex")
        .and_then(JsonValue::as_str)
        .unwrap();
    let r_digest = rc_json
        .get("action_digest_hex")
        .and_then(JsonValue::as_str)
        .unwrap();
    let r_exp = rc_json
        .get("approval_expires_unix_ms")
        .and_then(JsonValue::as_u64)
        .unwrap();
    let r_pending = PendingApproval {
        session_id: "e2-sess".to_owned(),
        challenge_nonce: parse_hex_16(r_nonce).unwrap(),
        action_sha256: parse_hex_32(r_digest).unwrap(),
        expires_mono_ms: r_exp,
        consumed: false,
    };
    let r_hmac = to_hex_lower(&r_pending.compute_hmac(&key_bytes));
    let r_approve = format!(
        "{{\"session_id\":\"e2-sess\",\"nonce_hex\":\"{r_nonce}\",\"action_digest_hex\":\"{r_digest}\",\"provided_hmac_hex\":\"{r_hmac}\"}}"
    );
    let (r_app_code, r_app_body) =
        http_request(&real_addr, "POST", "/v1/solace/approve", Some(&r_approve));
    assert_eq!(
        r_app_code, 503,
        "real mode without gate socket must fail closed with 503, got {r_app_code}: {r_app_body}"
    );
    let (r_rb_code, _) = http_request(
        &real_addr,
        "POST",
        "/v1/solace/rollback",
        Some(r#"{"session_id":"e2-sess"}"#),
    );
    assert_eq!(r_rb_code, 503);
}
