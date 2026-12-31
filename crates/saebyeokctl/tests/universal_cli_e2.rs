#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Stage 2 (`U-A1`) `saebyeokctl` CLI integration tests:
//! - `saebyeokctl import --input <hf-dir> --output <out-dir>` (Dense Llama, Dense Gemma2, Qwen4 MoE+PLE)
//! - `saebyeokctl serve-openai --bind 127.0.0.1:0 --model-dir <dir> --sim` (`GET /v1/models`,
//!   `POST /v1/chat/completions` JSON + SSE `stream: true`, `ExternalOpenAiBackend` round-trip,
//!   and clean `POST /v1/shutdown` exit).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use saebyeok_core::{
    BackendChatMessage, BackendChatRole, BackendInferRequest, InferenceBackendPort,
};
use saebyeok_slab::{emit_synthetic_dense_hf_fixture, emit_synthetic_qwen4_hf_fixture};
use saebyeokctl::external_openai::{ExternalOpenAiBackend, ExternalOpenAiConfig};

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

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_saebyeokctl")
}

fn temp_cli_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("saebyeokctl_ua1_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp cli dir");
    dir
}

#[test]
fn cli_import_dense_and_qwen4_fixtures_succeed() {
    let root = temp_cli_dir("import");
    let _guard = TempDirGuard(root.clone());

    // 1. Dense Llama
    let llama_hf = root.join("hf_llama");
    let llama_out = root.join("out_llama");
    emit_synthetic_dense_hf_fixture(&llama_hf, false).expect("emit llama");
    let st = Command::new(bin_path())
        .args([
            "import",
            "--input",
            llama_hf.to_str().unwrap(),
            "--output",
            llama_out.to_str().unwrap(),
        ])
        .output()
        .expect("run saebyeokctl import llama");
    assert!(
        st.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&st.stdout),
        String::from_utf8_lossy(&st.stderr)
    );
    let out = String::from_utf8_lossy(&st.stdout);
    assert!(out.contains("family=llama"));
    assert!(out.contains("abi=DHHOT002v3"));
    assert!(llama_out.join("model.saebyeok-hot").is_file());
    assert!(llama_out.join("model_arch.json").is_file());
    assert!(llama_out.join("tokenizer.json").is_file());

    // 2. Dense Gemma2
    let gemma_hf = root.join("hf_gemma");
    let gemma_out = root.join("out_gemma");
    emit_synthetic_dense_hf_fixture(&gemma_hf, true).expect("emit gemma");
    let st_g = Command::new(bin_path())
        .args([
            "import",
            "--input",
            gemma_hf.to_str().unwrap(),
            "--output",
            gemma_out.to_str().unwrap(),
        ])
        .output()
        .expect("run saebyeokctl import gemma");
    assert!(
        st_g.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&st_g.stderr)
    );
    assert!(String::from_utf8_lossy(&st_g.stdout).contains("DenseGeGlu"));

    // 3. Qwen4 MoE + HC4 + QSA + 1L MTP + DHPLE001
    let q4_hf = root.join("hf_qwen4");
    let q4_out = root.join("out_qwen4");
    emit_synthetic_qwen4_hf_fixture(&q4_hf).expect("emit qwen4");
    let st_q = Command::new(bin_path())
        .args([
            "import",
            "--input",
            q4_hf.to_str().unwrap(),
            "--output",
            q4_out.to_str().unwrap(),
        ])
        .output()
        .expect("run saebyeokctl import qwen4");
    assert!(
        st_q.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&st_q.stdout),
        String::from_utf8_lossy(&st_q.stderr)
    );
    let q_out = String::from_utf8_lossy(&st_q.stdout);
    assert!(q_out.contains("family=qwen4_moe"));
    assert!(q_out.contains("DHPLE001"));
    assert!(q4_out.join("model.saebyeok-hot").is_file());
    assert!(q4_out.join("model.saebyeok-slab").is_file());
    assert!(q4_out.join("model.saebyeok-ple").is_file());
    assert!(q4_out.join("model_arch.json").is_file());
}

#[test]
fn cli_serve_openai_models_completions_sse_and_external_client_roundtrip() {
    let root = temp_cli_dir("serve_openai");
    let _guard = TempDirGuard(root.clone());

    let llama_hf = root.join("hf_llama");
    let llama_out = root.join("out_llama");
    emit_synthetic_dense_hf_fixture(&llama_hf, false).expect("emit llama");
    let imp = Command::new(bin_path())
        .args([
            "import",
            "--input",
            llama_hf.to_str().unwrap(),
            "--output",
            llama_out.to_str().unwrap(),
        ])
        .output()
        .expect("import llama");
    assert!(imp.status.success());

    let mut child = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--model-dir",
            llama_out.to_str().unwrap(),
            "--sim",
            "--max-seq-len",
            "256",
            "--max-requests",
            "5",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn saebyeokctl serve-openai");

    let stdout = child.stdout.take().expect("piped stdout");
    let mut child_guard = ChildGuard(Some(child));

    let mut reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    reader
        .read_line(&mut ready_line)
        .expect("read server ready line");
    assert!(
        ready_line.contains("listening on http://"),
        "unexpected serve-openai startup line: {ready_line}"
    );
    let url_start = ready_line.find("http://").unwrap();
    let url = ready_line[url_start..]
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();
    let host_port = url.strip_prefix("http://").unwrap().to_owned();

    // 1. Round-trip via ExternalOpenAiBackend (GET /v1/models + POST /v1/chat/completions non-streaming)
    let client =
        ExternalOpenAiBackend::new(ExternalOpenAiConfig::new(&url, "out_llama")).expect("client");
    client.health_check().expect("serve-openai health ok");
    let models = client.list_models().expect("serve-openai /v1/models ok");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "out_llama");

    let resp = client
        .infer(&BackendInferRequest {
            model_id: "out_llama".to_owned(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "hello")],
            max_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: saebyeok_core::ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
        })
        .expect("serve-openai non-streaming completion ok");
    assert_eq!(resp.model_id, "out_llama");
    assert!(resp.completion_tokens > 0);

    // 2. Streaming SSE (`stream: true`) round-trip
    {
        let mut s = TcpStream::connect(&host_port).expect("connect for SSE");
        let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
        let body = r#"{"model":"out_llama","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).expect("write SSE request");
        let mut raw_resp = String::new();
        s.read_to_string(&mut raw_resp).expect("read SSE response");
        assert!(
            raw_resp.contains("text/event-stream"),
            "missing SSE header: {raw_resp}"
        );
        assert!(
            raw_resp.contains("\"chat.completion.chunk\""),
            "missing SSE chunk payload: {raw_resp}"
        );
        assert!(
            raw_resp.contains("data: [DONE]"),
            "missing SSE [DONE] sentinel: {raw_resp}"
        );
    }

    // 3. Unauthenticated POST /v1/shutdown is removed (404), and --max-requests=5 exits cleanly
    {
        let mut s = TcpStream::connect(&host_port).expect("connect for removed shutdown check");
        let req = format!(
            "POST /v1/shutdown HTTP/1.1\r\nHost: {host_port}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req.as_bytes()).expect("write shutdown");
        let mut raw = String::new();
        let _ = s.read_to_string(&mut raw);
        assert!(raw.contains("404 Not Found"), "expected 404, got: {raw}");
    }

    let mut c = child_guard.0.take().unwrap();
    let status = c.wait().expect("wait serve-openai clean exit");
    assert!(status.success(), "serve-openai did not exit cleanly: {status}");
}

#[test]
fn wave2_serve_openai_v1_health_models_load_unload_and_tools() {
    let root = temp_cli_dir("w2_openai_hotswap");
    let _guard = TempDirGuard(root.clone());

    let llama_hf = root.join("hf_llama");
    let llama_out = root.join("out_llama");
    emit_synthetic_dense_hf_fixture(&llama_hf, false).expect("emit llama");
    let imp1 = Command::new(bin_path())
        .args([
            "import",
            "--input",
            llama_hf.to_str().unwrap(),
            "--output",
            llama_out.to_str().unwrap(),
        ])
        .output()
        .expect("import llama");
    assert!(imp1.status.success());

    let gemma_hf = root.join("hf_gemma");
    let gemma_out = root.join("out_gemma");
    emit_synthetic_dense_hf_fixture(&gemma_hf, true).expect("emit gemma");
    let imp2 = Command::new(bin_path())
        .args([
            "import",
            "--input",
            gemma_hf.to_str().unwrap(),
            "--output",
            gemma_out.to_str().unwrap(),
        ])
        .output()
        .expect("import gemma");
    assert!(imp2.status.success());

    let mut child = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--model-dir",
            llama_out.to_str().unwrap(),
            "--sim",
            "--max-seq-len",
            "256",
            "--max-requests",
            "6",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve-openai");
    let stdout = child.stdout.take().expect("stdout");
    let mut child_guard = ChildGuard(Some(child));

    let mut reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    reader.read_line(&mut ready_line).expect("ready line");
    let url_start = ready_line.find("http://").unwrap();
    let url = ready_line[url_start..].split_whitespace().next().unwrap().to_owned();
    let host_port = url.strip_prefix("http://").unwrap().to_owned();

    let http_call = |method: &str, path: &str, body: &str| -> String {
        let mut s = TcpStream::connect(&host_port).expect("connect");
        let _ = s.set_read_timeout(Some(Duration::from_secs(15)));
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).expect("write");
        let mut out = String::new();
        s.read_to_string(&mut out).expect("read");
        out
    };

    // 1. GET /v1/health
    let h = http_call("GET", "/v1/health", "");
    assert!(h.contains("200 OK") && h.contains("\"status\":\"ok\""), "got: {h}");

    // 2. POST /v1/models/unload
    let unl = http_call("POST", "/v1/models/unload", "{}");
    assert!(unl.contains("200 OK") && unl.contains("\"unloaded\":true"), "got: {unl}");

    // 3. POST /v1/models/load -> hot-swap to out_gemma!
    let load_body = format!(
        "{{\"model_dir\":{}}}",
        saebyeok_core::json_escape_str(&gemma_out.to_string_lossy())
    );
    let loaded = http_call("POST", "/v1/models/load", &load_body);
    assert!(
        loaded.contains("200 OK") && loaded.contains("out_gemma"),
        "expected hot-swap to out_gemma, got: {loaded}"
    );

    // 4. GET /v1/models now lists out_gemma!
    let models = http_call("GET", "/v1/models", "");
    assert!(models.contains("out_gemma"), "expected out_gemma in /v1/models: {models}");

    // 5. POST /v1/chat/completions with tools + top_p + stop!
    let chat_body = r#"{"model":"out_gemma","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.5,"top_p":0.9,"stop":["STOP"],"tools":[{"type":"function","function":{"name":"get_time","description":"Return current time","parameters":{"type":"object","properties":{}}}}]}"#;
    let chat_resp = http_call("POST", "/v1/chat/completions", chat_body);
    assert!(
        chat_resp.contains("200 OK") && chat_resp.contains("\"chat.completion\""),
        "expected 200 chat completion with tools/top_p/stop, got: {chat_resp}"
    );

    // 6. Unauthenticated POST /v1/shutdown is removed (404), and --max-requests=6 exits cleanly
    let sd = http_call("POST", "/v1/shutdown", "");
    assert!(sd.contains("404 Not Found"), "expected 404, got: {sd}");
    let mut c = child_guard.0.take().unwrap();
    assert!(c.wait().expect("wait").success());
}
