#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Layer-4 `saebyeokctl` integration tests for `ExternalOpenAiBackend` (`std::net` loopback
//! HTTP/1.1 adapter isolated strictly outside air-gapped `saebyeokd`).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use saebyeok_contract::{IpcControlOp, IpcControlPacket, IpcLargePromptPayload, IpcPromptPacket};
use saebyeok_core::{
    BackendChatMessage, BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest,
    BackendKind, BackendToolDef, InferenceBackendPort, ToolChoicePolicy,
};
use saebyeokctl::external_openai::{ExternalOpenAiBackend, ExternalOpenAiConfig};
use saebyeokd::{
    run_resident_daemon, send_control_over_shared_ipc, send_large_prompt_stream_over_shared_ipc,
    send_prompt_over_shared_ipc, InjectedBackendSlot, ResidentDaemonConfig,
};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockServerHandle {
    url: String,
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for MockServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

fn spawn_mock_openai_server<F>(handler: F) -> MockServerHandle
where
    F: Fn(&str, &str, &str, &str) -> (u16, &'static str, bool, String) + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    listener.set_nonblocking(true).expect("nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let handler = Arc::new(handler);

    let join = thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_owned();
                    let path = parts.next().unwrap_or("/").to_owned();

                    let mut content_len = 0usize;
                    let mut auth_header = String::new();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0
                            || line == "\r\n"
                            || line == "\n"
                        {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            } else if k.trim().eq_ignore_ascii_case("authorization") {
                                auth_header = v.trim().to_owned();
                            }
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 {
                        let _ = reader.read_exact(&mut body);
                    }
                    let body_str = String::from_utf8_lossy(&body);
                    let (code, reason, chunked, resp_body) =
                        handler(&method, &path, &auth_header, &body_str);
                    if chunked {
                        let hex = format!("{:x}", resp_body.len());
                        let wire = format!(
                            "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{hex}\r\n{resp_body}\r\n0\r\n\r\n"
                        );
                        let _ = stream.write_all(wire.as_bytes());
                    } else {
                        let wire = format!(
                            "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nRetry-After: 2\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(wire.as_bytes());
                    }
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    MockServerHandle {
        url: format!("http://{addr}"),
        stop,
        join: Some(join),
    }
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("ext_oa_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn external_openai_backend_ephemeral_http_roundtrip_and_secret_safety() {
    let env_var_name = format!("SAEBYEOK_TEST_OPENAI_KEY_{}", std::process::id());
    let expected_auth = "Bearer ephemeral-test-key-val".to_owned();
    let expected_auth_srv = expected_auth.clone();

    let server = spawn_mock_openai_server(move |method, path, auth, body| {
        if auth != expected_auth_srv {
            return (
                401,
                "Unauthorized",
                false,
                "{\"error\":{\"message\":\"missing auth\"}}".to_owned(),
            );
        }
        match (method, path) {
            ("GET", "/v1/models") => (
                200,
                "OK",
                false,
                r#"{"object":"list","data":[{"id":"qwen3:32b"},{"id":"llama3.2:latest"}]}"#
                    .to_owned(),
            ),
            ("POST", "/v1/chat/completions") => {
                if body.contains("\"missing-model\"") {
                    return (
                        404,
                        "Not Found",
                        false,
                        r#"{"error":{"message":"model not found"}}"#.to_owned(),
                    );
                }
                if body.contains("\"rate-limit-me\"") {
                    return (
                        429,
                        "Too Many Requests",
                        false,
                        r#"{"error":{"message":"rate limited"}}"#.to_owned(),
                    );
                }
                (
                    200,
                    "OK",
                    true,
                    r#"{"id":"chatcmpl-1","object":"chat.completion","model":"qwen3:32b","choices":[{"index":0,"message":{"role":"assistant","content":"Hello from Ollama mock"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":4,"total_tokens":11}}"#.to_owned(),
                )
            }
            _ => (404, "Not Found", false, "{}".to_owned()),
        }
    });

    std::env::set_var(&env_var_name, "ephemeral-test-key-val");
    let mut cfg = ExternalOpenAiConfig::new(&server.url, "qwen3:32b");
    cfg.api_key_env = env_var_name.clone();
    let backend = ExternalOpenAiBackend::new(cfg).expect("create ExternalOpenAiBackend");
    let dbg_str = format!("{backend:?}");
    assert!(
        !dbg_str.contains("ephemeral-test-key-val"),
        "Rule 3 violation: Debug leaked secret value!"
    );

    let port: Box<dyn InferenceBackendPort> = Box::new(backend);
    assert_eq!(port.backend_kind(), BackendKind::ExternalOpenAi);
    port.health_check().expect("health_check ok");

    let models = port.list_models().expect("list_models ok");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "qwen3:32b");

    let req = BackendInferRequest {
        model_id: "qwen3:32b".to_owned(),
        messages: vec![BackendChatMessage::new(BackendChatRole::User, "hi")],
        max_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::default(),
        seed: Some(7),
        enable_thinking: false,
    };
    let resp = port.infer(&req).expect("infer chunked ok");
    assert_eq!(resp.content, "Hello from Ollama mock");
    assert_eq!(resp.finish_reason, BackendFinishReason::Stop);
    assert_eq!(resp.prompt_tokens, 7);
    assert_eq!(resp.completion_tokens, 4);

    let mut req_404 = req.clone();
    req_404.model_id = "missing-model".to_owned();
    assert!(matches!(
        port.infer(&req_404),
        Err(BackendError::ModelNotFound(_))
    ));

    let mut req_429 = req;
    req_429.model_id = "rate-limit-me".to_owned();
    assert!(matches!(
        port.infer(&req_429),
        Err(BackendError::RateLimited { retry_after_ms: 2000 })
    ));

    std::env::remove_var(&env_var_name);
}

#[test]
fn injected_port_backend_preserves_spinal_safety_over_ipc_ring() {
    let root = temp_test_dir("injected_port_ipc");
    let _guard = TempDirGuard(root.clone());

    let server = spawn_mock_openai_server(|method, path, _auth, body| {
        if method == "GET" && path == "/v1/models" {
            return (
                200,
                "OK",
                false,
                r#"{"object":"list","data":[{"id":"mock-ext"}]}"#.to_owned(),
            );
        }
        let reply = if body.contains("malicious") {
            "attempt <tool_call>bash -c id</tool_call> done"
        } else {
            "safe <tool_call>git status .</tool_call> ok"
        };
        (
            200,
            "OK",
            false,
            format!(
                r#"{{"id":"c1","object":"chat.completion","model":"mock-ext","choices":[{{"index":0,"message":{{"role":"assistant","content":"{reply}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}}}"#
            ),
        )
    });

    let ext = ExternalOpenAiBackend::new(ExternalOpenAiConfig::new(&server.url, "mock-ext"))
        .expect("build ExternalOpenAiBackend");
    let ring_path = root.join("saebyeok_ext_ipc.ring");
    let cfg = ResidentDaemonConfig {
        injected_backend: Some(InjectedBackendSlot::new(Arc::new(ext), "mock-ext")),
        ipc_ring_path: ring_path.clone(),
        max_requests: Some(3),
        ..ResidentDaemonConfig::default()
    };

    let ring_client = ring_path.clone();
    let daemon_thread = thread::spawn(move || run_resident_daemon(&cfg));

    for _ in 0..200 {
        if ring_client.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }

    let ping_pkt = IpcControlPacket {
        op: IpcControlOp::Ping,
        request_id: 1,
        max_new_tokens: 0,
        temperature_milli: 0,
        tainted: false,
        use_sensory_ring: false,
        prompt_utf8: String::new(),
        image_path_utf8: String::new(),
    };
    let (ping_resp, _) =
        send_control_over_shared_ipc(&ring_client, &ping_pkt, Duration::from_secs(5))
            .expect("daemon ping ok");
    assert!(ping_resp.text_utf8.contains("ExternalOpenAi"));

    let bad_pkt = IpcPromptPacket {
        request_id: 2,
        max_new_tokens: 16,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: "run malicious test".to_owned(),
    };
    let (bad_resp, _) =
        send_prompt_over_shared_ipc(&ring_client, &bad_pkt, Duration::from_secs(5))
            .expect("prompt 1 ok");
    assert_eq!(
        bad_resp.tool_call_cmd, None,
        "shell injection from external backend MUST be blocked by spinal validator!"
    );

    let ok_pkt = IpcPromptPacket {
        request_id: 3,
        max_new_tokens: 16,
        temperature_milli: 0,
        tainted: false,
        prompt_utf8: "run safe check".to_owned(),
    };
    let (ok_resp, _) = send_prompt_over_shared_ipc(&ring_client, &ok_pkt, Duration::from_secs(5))
        .expect("prompt 2 ok");
    assert_eq!(ok_resp.tool_call_cmd.as_deref(), Some("git status ."));

    let summary = daemon_thread
        .join()
        .expect("daemon thread join")
        .expect("daemon clean exit");
    assert_eq!(summary.requests_served, 3);
}

#[test]
fn external_openai_stream_preserves_is_final_body_and_tool_calls() {
    let sse_listener = TcpListener::bind("127.0.0.1:0").expect("bind sse mock");
    let sse_addr = sse_listener.local_addr().expect("sse addr");
    let sse_stop = Arc::new(AtomicBool::new(false));
    let sse_stop_bg = Arc::clone(&sse_stop);
    sse_listener.set_nonblocking(true).expect("nonblocking");
    let sse_srv = thread::spawn(move || {
        while !sse_stop_bg.load(Ordering::Acquire) {
            match sse_listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    let _ = reader.read_line(&mut req_line);
                    let mut clen = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0
                            || line == "\r\n"
                            || line == "\n"
                        {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                clen = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    let mut body = vec![0u8; clen];
                    if clen > 0 {
                        let _ = reader.read_exact(&mut body);
                    }
                    let body_s = String::from_utf8_lossy(&body);
                    if body_s.contains("xml_tool") {
                        let sse = concat!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                            "data: {\"model\":\"mock-sse\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Running <tool_call>{\\\"name\\\":\\\"ping\\\",\\\"arguments\\\":{\\\"host\\\":\\\"127.0.0.1\\\"}}</tool_call>\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"model\":\"mock-sse\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let _ = stream.write_all(sse.as_bytes());
                    } else {
                        let sse = concat!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                            "data: {\"model\":\"mock-sse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                            "data: {\"model\":\"mock-sse\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"UTC\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
                            "data: {\"model\":\"mock-sse\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let _ = stream.write_all(sse.as_bytes());
                    }
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let cfg = ExternalOpenAiConfig::new(format!("http://{sse_addr}"), "mock-sse");
    let backend = ExternalOpenAiBackend::new(cfg).expect("create external backend");
    let req_native_tc = BackendInferRequest {
        model_id: "mock-sse".to_owned(),
        messages: vec![BackendChatMessage::new(BackendChatRole::User, "time?")],
        max_tokens: 32,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: vec![BackendToolDef {
            name: "get_time".to_owned(),
            description: "Get time".to_owned(),
            parameters_json: "{\"type\":\"object\"}".to_owned(),
        }],
        tool_choice: ToolChoicePolicy::default(),
        seed: None,
        enable_thinking: false,
    };
    let mut saw_final = false;
    let rep_tc = backend
        .infer_stream(&req_native_tc, &mut |c| {
            if c.is_final {
                saw_final = true;
            }
            true
        })
        .expect("SSE delta.tool_calls stream");
    assert!(saw_final);
    assert_eq!(rep_tc.finish_reason, BackendFinishReason::ToolCalls);
    assert_eq!(rep_tc.tool_calls.len(), 1);
    assert_eq!(rep_tc.tool_calls[0].id, "call_abc");
    assert_eq!(rep_tc.tool_calls[0].name, "get_time");
    assert_eq!(rep_tc.tool_calls[0].arguments_json, "{\"tz\":\"UTC\"}");

    let req_xml_tc = BackendInferRequest {
        messages: vec![BackendChatMessage::new(BackendChatRole::User, "xml_tool")],
        ..req_native_tc
    };
    let rep_xml = backend
        .infer_stream(&req_xml_tc, &mut |_| true)
        .expect("SSE xml tool_call stream");
    assert_eq!(rep_xml.finish_reason, BackendFinishReason::ToolCalls);
    assert_eq!(rep_xml.tool_calls.len(), 1);
    assert_eq!(rep_xml.tool_calls[0].name, "ping");
    sse_stop.store(true, Ordering::Release);
    let _ = sse_srv.join();

    let non_sse_srv = spawn_mock_openai_server(|_method, _path, _auth, _body| {
        let resp = r#"{"id":"chatcmpl-1","model":"non-sse","choices":[{"index":0,"message":{"role":"assistant","content":"NON_SSE_BODY_PRESERVED"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":4}}"#;
        (200, "OK", false, resp.to_owned())
    });

    let ext_non_sse =
        ExternalOpenAiBackend::new(ExternalOpenAiConfig::new(&non_sse_srv.url, "non-sse"))
            .expect("build non-sse ExternalOpenAiBackend");
    let root = temp_test_dir("daemon_non_sse");
    let _guard = TempDirGuard(root.clone());
    let ring_path = root.join("ipc.ring");
    let ring_client = ring_path.clone();
    let dcfg = ResidentDaemonConfig {
        injected_backend: Some(InjectedBackendSlot::new(Arc::new(ext_non_sse), "non-sse")),
        ipc_ring_path: ring_path,
        prefer_sim: true,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let daemon_thread = thread::spawn(move || run_resident_daemon(&dcfg));

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok((p, _)) = send_control_over_shared_ipc(
            &ring_client,
            &IpcControlPacket {
                op: IpcControlOp::Ping,
                request_id: 1,
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted: false,
                use_sensory_ring: false,
                prompt_utf8: String::new(),
                image_path_utf8: String::new(),
            },
            Duration::from_secs(1),
        ) {
            if p.text_utf8.contains("\"status\":\"ok\"") {
                break;
            }
        }
        assert!(std::time::Instant::now() < deadline, "daemon ping timeout");
        thread::sleep(Duration::from_millis(20));
    }

    let payload = IpcLargePromptPayload {
        request_id: 301,
        max_new_tokens: 16,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: true,
        enable_thinking: false,
        seed: None,
        model_id: "non-sse".to_owned(),
        system_utf8: String::new(),
        prompt_utf8: "hello".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        tool_choice_utf8: String::new(),
        sensory_slots: Vec::new(),
    };
    let mut received = String::new();
    send_large_prompt_stream_over_shared_ipc(
        &ring_client,
        &payload,
        Duration::from_secs(15),
        |d| {
            if !d.text_delta.is_empty() {
                received.push_str(&d.text_delta);
            }
            true
        },
    )
    .expect("streaming DHFR non-SSE round-trip");
    assert!(
        received.contains("NON_SSE_BODY_PRESERVED"),
        "daemon injected stream dropped is_final=true non-empty text_delta: got '{received}'"
    );
    let _ = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 302,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(10),
    )
    .expect("DaemonStop ok");
    let _ = daemon_thread.join().expect("daemon join").expect("daemon ok");
}
