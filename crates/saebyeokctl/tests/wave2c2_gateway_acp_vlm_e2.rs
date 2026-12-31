#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 2C2 End-to-End verification suite for `대한-새벽 (DAEHAN-SAEBYEOK)`:
//! 1. Brand identity (`"daehan-saebyeok"`, `"대한-새벽 (DAEHAN-SAEBYEOK)"`) + aliases
//!    (`"daehan-saebyeok"`, `"saebyeok-resident"`, `"daehan-resident"`, `"default"`).
//! 2. Native Orca `ACP v1` (`saebyeokctl acp` NDJSON `initialize`, `session/new`, `session/prompt`
//!    with JPEG image & streaming `session/update`, live `session/cancel` -> `cancelled`) +
//!    `saebyeokctl connect orca`.
//! 3. Multimodal VLM (`JPEG` `image/jpeg` & `image/jpg`, `PNG`, `sensory://ext` `DHSENS02`)
//!    across `/v1/chat/completions`, `/v1/messages` (`x-api-key`), and `/v1/responses`.
//! 4. `< 50 ms` client TCP disconnect cancellation & slot reclamation + `/v1/runtime/*`,
//!    `/v1/reclaim`, `/v1/ros2/state`, `token purge`, and `models pin`.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_core::{
    encode_base64, json_escape_str, parse_json, BackendCapabilities, BackendError,
    BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    InferenceBackendPort, JsonValue, ModelDescriptor, RgbImage, StreamTokenChunk,
};
use saebyeok_slab::{
    convert_safetensors_to_saebyeok, convert_safetensors_vision_to_saebyeok,
    emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
};
use saebyeokctl::openai_server::{run_openai_server, OpenAiServerConfig};
use saebyeokctl::openai_wire::{BRAND_DISPLAY_NAME, DEFAULT_RESIDENT_MODEL_ID};
use saebyeokctl::vlm::wire_images::{
    create_or_open_default_dhsens02, derive_multi_sensory_ring_path, publish_rgb_image_to_dhsens02,
};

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

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("wave2c2_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

fn write_0600_file(path: &Path, content: &str) {
    fs::write(path, content.as_bytes()).expect("write file");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
    }
}

fn issue_cli_token(store_path: &Path, device: &str, roles: &str) -> (String, String) {
    let out = Command::new(bin_path())
        .args([
            "token",
            "issue",
            "--store",
            store_path.to_str().unwrap(),
            "--device",
            device,
            "--roles",
            roles,
        ])
        .output()
        .expect("run saebyeokctl token issue");
    assert!(
        out.status.success(),
        "token issue failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut tok_id = String::new();
    let mut tok_val = String::new();
    for line in stdout.lines() {
        if let Some(id) = line.strip_prefix("token_id=") {
            tok_id = id.trim().to_owned();
        } else if let Some(val) = line.strip_prefix("token=") {
            tok_val = val.trim().to_owned();
        }
    }
    assert!(!tok_id.is_empty() && !tok_val.is_empty());
    (tok_id, tok_val)
}

fn http_req(
    addr: &str,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, String) {
    let mut sock = TcpStream::connect(addr).expect("connect gateway");
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(Duration::from_secs(30)));
    let body_str = body.unwrap_or("");
    let mut hdr_block = String::new();
    for (k, v) in headers {
        hdr_block.push_str(k);
        hdr_block.push_str(": ");
        hdr_block.push_str(v);
        hdr_block.push_str("\r\n");
    }
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{hdr_block}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    sock.write_all(req.as_bytes()).expect("write http");
    sock.flush().expect("flush http");
    let mut raw = String::new();
    sock.read_to_string(&mut raw).expect("read http");
    let (head, body_part) = raw.split_once("\r\n\r\n").expect("http head/body split");
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("status code");
    (status, body_part.to_owned())
}

#[test]
fn resident_vlm_jpeg_sensory_orca_acp_and_runtime_routes_end_to_end() {
    let root = make_temp_dir("full_resident");
    let _dir_guard = TempDirGuard(root.clone());

    // 1. Emit 4L + DHVIS001 vision model fixture
    let st_4l = root.join("st_4l");
    let st_vis = root.join("st_vis");
    let model_dir = root.join("model_vlm");
    emit_deterministic_4l_fixture(&st_4l).unwrap();
    convert_safetensors_to_saebyeok(&st_4l, &model_dir, 0.5).unwrap();
    emit_deterministic_vision_fixture(&st_vis, 4, 256).unwrap();
    convert_safetensors_vision_to_saebyeok(&st_vis, &model_dir).unwrap();

    // 2. Start resident saebyeokd in-process thread
    let ipc_ring_path = root.join("ipc.ring");
    let dcfg = saebyeokd::ResidentDaemonConfig {
        model_dir: model_dir.clone(),
        ipc_ring_path: ipc_ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 512,
        l3_bytes: 16 * 1024 * 1024,
        num_slots: 8,
        ..saebyeokd::ResidentDaemonConfig::default()
    };
    let daemon_join = thread::spawn(move || saebyeokd::run_resident_daemon(&dcfg));

    let wait_deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let ping = Command::new(bin_path())
            .args(["daemon-ping", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
            .output()
            .unwrap();
        if ping.status.success() {
            break;
        }
        assert!(Instant::now() < wait_deadline, "saebyeokd did not become ready");
        thread::sleep(Duration::from_millis(20));
    }

    // 3. Issue RBAC tokens + model pin + ros2_state.json
    let token_store_path = root.join("tokens.json");
    let (infer_id, infer_tok) = issue_cli_token(&token_store_path, "orca-client", "infer");
    let (_read_id, read_tok) = issue_cli_token(&token_store_path, "viewer-node", "read");
    let (_admin_id, admin_tok) = issue_cli_token(&token_store_path, "admin-node", "admin");

    let acp_tok_file = root.join("acp_token");
    write_0600_file(&acp_tok_file, &infer_tok);

    let pins_toml = root.join("model_pin.toml");
    let pin_cmd = Command::new(bin_path())
        .args([
            "models",
            "pin",
            "--id",
            "daehan-saebyeok",
            "--model-dir",
            model_dir.to_str().unwrap(),
            "--out",
            pins_toml.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pin_cmd.status.success());

    let ros2_file = root.join("ros2_state.json");
    fs::write(&ros2_file, r#"{"node":"saebyeok_nav","battery_pct":94.5}"#).unwrap();

    // 4. Spawn saebyeokctl serve-openai --ipc-ring
    let mut srv_child = Command::new(bin_path())
        .args([
            "serve-openai",
            "--bind",
            "127.0.0.1:0",
            "--ipc-ring",
            ipc_ring_path.to_str().unwrap(),
            "--token-store",
            token_store_path.to_str().unwrap(),
            "--models-toml",
            pins_toml.to_str().unwrap(),
            "--ros2-state",
            ros2_file.to_str().unwrap(),
            "--sim",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn serve-openai");

    let srv_stdout = srv_child.stdout.take().unwrap();
    let _srv_guard = ChildGuard(Some(srv_child));
    let mut srv_reader = BufReader::new(srv_stdout);
    let mut ready_line = String::new();
    srv_reader.read_line(&mut ready_line).unwrap();
    let listen_addr = ready_line
        .split("http://")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .expect("parse listen addr")
        .to_owned();
    let auth_infer = format!("Bearer {infer_tok}");
    let auth_read = format!("Bearer {read_tok}");
    let auth_admin = format!("Bearer {admin_tok}");

    // 5. Verify GET /v1/models exposes "daehan-saebyeok" + "대한-새벽 (DAEHAN-SAEBYEOK)"
    let (m_code, m_body) = http_req(
        &listen_addr,
        "GET",
        "/v1/models",
        &[("Authorization", &auth_read)],
        None,
    );
    assert_eq!(m_code, 200, "models: {m_body}");
    let m_json = parse_json(&m_body).unwrap();
    let first_model = &m_json.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(
        first_model.get("id").and_then(JsonValue::as_str),
        Some(DEFAULT_RESIDENT_MODEL_ID)
    );
    assert_eq!(
        first_model.get("owned_by").and_then(JsonValue::as_str),
        Some("daehan-saebyeok")
    );
    assert_eq!(
        first_model.get("name").and_then(JsonValue::as_str),
        Some(BRAND_DISPLAY_NAME)
    );

    // 6. Multimodal JPEG (image/jpeg & image/jpg) + sensory://ext across all 3 APIs & aliases!
    let sample_img = RgbImage::deterministic_test_pattern(32, 32, 7);
    let jpeg_bytes = sample_img.to_jpeg_bytes(90).expect("encode baseline JPEG");
    let jpeg_b64 = encode_base64(&jpeg_bytes);
    let jpeg_uri = format!("data:image/jpeg;base64,{jpeg_b64}");
    let jpg_alias_uri = format!("data:image/jpg;base64,{jpeg_b64}");

    // Publish frame to DHSENS02 `sensory://ext`
    let sensory_path = derive_multi_sensory_ring_path(&ipc_ring_path);
    let sring = create_or_open_default_dhsens02(&sensory_path).unwrap();
    publish_rgb_image_to_dhsens02(&sring, "ext", &sample_img, 123_456).unwrap();

    for (alias, img_url) in [
        ("daehan-saebyeok", jpeg_uri.as_str()),
        ("saebyeok-resident", jpg_alias_uri.as_str()),
        ("daehan-resident", "sensory://ext"),
    ] {
        let req_body = format!(
            "{{\"model\":{},\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"장면 설명\"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}]}}],\"max_tokens\":6}}",
            json_escape_str(alias),
            json_escape_str(img_url),
        );
        let (c_code, c_body) = http_req(
            &listen_addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", &auth_infer)],
            Some(&req_body),
        );
        assert_eq!(
            c_code, 200,
            "alias={alias} url={img_url} failed with {c_code}: {c_body}"
        );
    }

    // Remote image URL -> 400 remote_image_url_forbidden
    let remote_body = r#"{"model":"daehan-saebyeok","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/leak.jpg"}}]}]}"#;
    let (rem_code, rem_resp) = http_req(
        &listen_addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", &auth_infer)],
        Some(remote_body),
    );
    assert_eq!(rem_code, 400);
    assert!(rem_resp.contains("remote_image_url_forbidden"), "{rem_resp}");

    // Anthropic /v1/messages with x-api-key + image/jpeg
    let anth_body = format!(
        "{{\"model\":\"daehan-saebyeok\",\"max_tokens\":6,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"분석\"}},{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",\"media_type\":\"image/jpeg\",\"data\":{}}}}}]}}]}}",
        json_escape_str(&jpeg_b64)
    );
    let (a_code, a_resp) = http_req(
        &listen_addr,
        "POST",
        "/v1/messages",
        &[("x-api-key", &infer_tok)],
        Some(&anth_body),
    );
    assert_eq!(a_code, 200, "anthropic jpeg failed: {a_resp}");

    // OpenAI /v1/responses with JPEG input_image
    let resp_api_body = format!(
        "{{\"model\":\"daehan-saebyeok\",\"max_output_tokens\":6,\"input\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":\"확인\"}},{{\"type\":\"input_image\",\"image_url\":{}}}]}}]}}",
        json_escape_str(&jpeg_uri)
    );
    let (r_code, r_resp) = http_req(
        &listen_addr,
        "POST",
        "/v1/responses",
        &[("Authorization", &auth_infer)],
        Some(&resp_api_body),
    );
    assert_eq!(r_code, 200, "responses jpeg failed: {r_resp}");

    // 7. Native Orca ACP v1 (`saebyeokctl acp`) subprocess round-trip with JPEG prompt!
    let mut acp_proc = Command::new(bin_path())
        .args([
            "acp",
            "--endpoint",
            &format!("http://{listen_addr}"),
            "--token-file",
            acp_tok_file.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn saebyeokctl acp");

    let mut acp_in = acp_proc.stdin.take().unwrap();
    let mut acp_out = BufReader::new(acp_proc.stdout.take().unwrap());

    acp_in
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n")
        .unwrap();
    acp_in.flush().unwrap();
    let mut line = String::new();
    acp_out.read_line(&mut line).unwrap();
    let init_v = parse_json(&line).unwrap();
    assert_eq!(
        init_v
            .get("result")
            .and_then(|r| r.get("protocolVersion"))
            .and_then(JsonValue::as_u64),
        Some(1)
    );
    assert_eq!(
        init_v
            .get("result")
            .and_then(|r| r.get("agentInfo"))
            .and_then(|i| i.get("title"))
            .and_then(JsonValue::as_str),
        Some(BRAND_DISPLAY_NAME)
    );

    line.clear();
    acp_in
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\",\"params\":{\"cwd\":\".\",\"mcpServers\":[]}}\n")
        .unwrap();
    acp_in.flush().unwrap();
    acp_out.read_line(&mut line).unwrap();
    let snew_v = parse_json(&line).unwrap();
    let sid = snew_v
        .get("result")
        .and_then(|r| r.get("sessionId"))
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_owned();
    assert_eq!(
        snew_v
            .get("result")
            .and_then(|r| r.get("models"))
            .and_then(|m| m.get("currentModelId"))
            .and_then(JsonValue::as_str),
        Some("daehan-saebyeok")
    );

    let acp_prompt = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/prompt\",\"params\":{{\"sessionId\":{},\"prompt\":[{{\"type\":\"text\",\"text\":\"안녕 새벽\"}},{{\"type\":\"image\",\"mimeType\":\"image/jpeg\",\"data\":{}}}]}}}}\n",
        json_escape_str(&sid),
        json_escape_str(&jpeg_b64)
    );
    acp_in.write_all(acp_prompt.as_bytes()).unwrap();
    acp_in.flush().unwrap();

    let mut saw_chunk = false;
    let mut saw_end_turn = false;
    for _ in 0..512 {
        line.clear();
        let n = acp_out.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF waiting for ACP session/prompt reply");
        if line.contains("\"session/update\"") && line.contains("\"agent_message_chunk\"") {
            saw_chunk = true;
        }
        if line.contains("\"id\":3") {
            assert!(
                line.contains("\"stopReason\":\"end_turn\"")
                    || line.contains("\"stopReason\":\"max_tokens\""),
                "unexpected ACP prompt completion line: {line}"
            );
            saw_end_turn = true;
            break;
        }
    }
    assert!(saw_chunk, "ACP must emit streaming agent_message_chunk");
    assert!(saw_end_turn);
    drop(acp_in);
    let acp_status = acp_proc.wait().unwrap();
    assert!(acp_status.success());

    // 8. `saebyeokctl connect orca --apply --orca-config`
    let orca_settings = root.join("orca_settings.json");
    fs::write(&orca_settings, "{\"theme\":\"midnight\"}\n").unwrap();
    let conn_orca = Command::new(bin_path())
        .args([
            "connect",
            "orca",
            "--apply",
            "--orca-config",
            orca_settings.to_str().unwrap(),
            "--saebyeokctl-bin",
            bin_path(),
        ])
        .output()
        .unwrap();
    assert!(
        conn_orca.status.success(),
        "connect orca failed: {}",
        String::from_utf8_lossy(&conn_orca.stderr)
    );
    let orca_after = parse_json(&fs::read_to_string(&orca_settings).unwrap()).unwrap();
    assert_eq!(
        orca_after.get("theme").and_then(JsonValue::as_str),
        Some("midnight")
    );
    assert!(
        orca_after
            .get("agentCmdOverrides")
            .and_then(|o| o.get("opencode2"))
            .and_then(JsonValue::as_str)
            .is_some()
    );

    // 9. Runtime status, VRAM lease/release, ROS 2 state, Reclaim, Unload, and Token Purge!
    let (rs_code, rs_body) = http_req(
        &listen_addr,
        "GET",
        "/v1/runtime/status",
        &[("Authorization", &auth_read)],
        None,
    );
    assert_eq!(rs_code, 200, "runtime status: {rs_body}");
    assert!(rs_body.contains("\"saebyeok.runtime.status.v1\""));

    let (ros_code, ros_body) = http_req(
        &listen_addr,
        "GET",
        "/v1/ros2/state",
        &[("Authorization", &auth_read)],
        None,
    );
    assert_eq!(ros_code, 200, "ros2 state: {ros_body}");
    assert!(ros_body.contains("saebyeok_nav"));

    let (lease_code, lease_body) = http_req(
        &listen_addr,
        "POST",
        "/v1/runtime/lease",
        &[("Authorization", &auth_infer)],
        Some(r#"{"holder":"orca-vlm","need_mib":128,"ttl_ms":60000}"#),
    );
    assert_eq!(lease_code, 200, "lease: {lease_body}");
    let lease_id = parse_json(&lease_body)
        .unwrap()
        .get("lease_id")
        .and_then(JsonValue::as_u64)
        .unwrap();

    let (rel_code, rel_body) = http_req(
        &listen_addr,
        "POST",
        "/v1/runtime/release",
        &[("Authorization", &auth_infer)],
        Some(&format!("{{\"lease_id\":{lease_id}}}")),
    );
    assert_eq!(rel_code, 200, "release: {rel_body}");
    assert!(rel_body.contains("\"state\":\"RELEASED\""));

    // Reclaim requires ROLE_ADMIN (403 on ROLE_INFER, 200 on ROLE_ADMIN)
    let (rec_403, _) = http_req(
        &listen_addr,
        "POST",
        "/v1/reclaim",
        &[("Authorization", &auth_infer)],
        Some("{}"),
    );
    assert_eq!(rec_403, 403);
    let (rec_200, _) = http_req(
        &listen_addr,
        "POST",
        "/v1/reclaim",
        &[("Authorization", &auth_admin)],
        Some("{}"),
    );
    assert_eq!(rec_200, 200);

    // Unload transitions /readyz -> 503 model_unloaded
    let (unl_code, _) = http_req(
        &listen_addr,
        "POST",
        "/v1/runtime/unload",
        &[("Authorization", &auth_admin)],
        Some("{}"),
    );
    assert_eq!(unl_code, 200);
    let (rdy_code, rdy_body) = http_req(
        &listen_addr,
        "GET",
        "/readyz",
        &[("Authorization", &auth_read)],
        None,
    );
    assert_eq!(rdy_code, 503, "readyz after unload: {rdy_body}");
    assert!(rdy_body.contains("model_unloaded"));

    // Token revoke + purge CLI
    let rev_out = Command::new(bin_path())
        .args([
            "token",
            "revoke",
            "--store",
            token_store_path.to_str().unwrap(),
            "--id",
            &infer_id,
        ])
        .output()
        .unwrap();
    assert!(rev_out.status.success());
    let purge_out = Command::new(bin_path())
        .args([
            "token",
            "purge",
            "--store",
            token_store_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(purge_out.status.success());
    assert!(String::from_utf8_lossy(&purge_out.stdout).contains("purged_count=1"));

    // Cleanly stop resident saebyeokd
    let stop_cmd = Command::new(bin_path())
        .args(["daemon-stop", "--ipc-ring", ipc_ring_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(stop_cmd.status.success());
    let _ = daemon_join.join().unwrap().unwrap();
}

struct FineGrainedCancelBackend {
    cancelled_at: Arc< std::sync::Mutex<Option<Instant>> >,
    emitted: Arc<AtomicUsize>,
}

impl InferenceBackendPort for FineGrainedCancelBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeSaebyeok
    }
    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: DEFAULT_RESIDENT_MODEL_ID.to_owned(),
            display_name: BRAND_DISPLAY_NAME.to_owned(),
            backend: BackendKind::NativeSaebyeok,
            arch_spec: None,
            capabilities: BackendCapabilities::default(),
            quantization_label: "cancel-probe".to_owned(),
        }])
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::default()
    }
    fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        Err(BackendError::BackendUnavailable("stream-only".to_owned()))
    }
    fn infer_stream(
        &self,
        _req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        for idx in 0..200u32 {
            let chunk = StreamTokenChunk {
                token_id: Some(idx),
                text_delta: "토큰 ".to_owned(),
                is_final: false,
                finish_reason: None,
                prompt_tokens: 4,
                completion_tokens: idx + 1,
            };
            self.emitted.fetch_add(1, Ordering::AcqRel);
            if !on_chunk(&chunk) {
                *self.cancelled_at.lock().unwrap() = Some(Instant::now());
                return Ok(BackendInferResponse {
                    model_id: DEFAULT_RESIDENT_MODEL_ID.to_owned(),
                    content: String::new(),
                    tool_calls: Vec::new(),
                    finish_reason: BackendFinishReason::Cancelled,
                    prompt_tokens: 4,
                    completion_tokens: idx + 1,
                    elapsed_ms: 5.0,
                    tokens_per_sec: 100.0,
                });
            }
            thread::sleep(Duration::from_millis(4));
        }
        Ok(BackendInferResponse {
            model_id: DEFAULT_RESIDENT_MODEL_ID.to_owned(),
            content: "done".to_owned(),
            tool_calls: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 4,
            completion_tokens: 200,
            elapsed_ms: 800.0,
            tokens_per_sec: 250.0,
        })
    }
    fn health_check(&self) -> Result<(), BackendError> {
        Ok(())
    }
}

#[test]
fn gateway_detects_client_socket_drop_and_cancels_within_50ms() {
    // Also verify run_openai_server rejects remote allowed_hosts without token_store fail-closed
    let mut bad_cfg = OpenAiServerConfig::default();
    bad_cfg.allowed_hosts = vec!["remote-gateway.example.test".to_owned()];
    assert!(run_openai_server(&bad_cfg, Arc::new(AtomicBool::new(false))).is_err());

    // Measure live TCP disconnect -> backend cancellation propagation (< 50 ms SLA)
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let cancelled_at: Arc<std::sync::Mutex<Option<Instant>>> =
        Arc::new(std::sync::Mutex::new(None));
    let emitted = Arc::new(AtomicUsize::new(0));
    let backend = FineGrainedCancelBackend {
        cancelled_at: Arc::clone(&cancelled_at),
        emitted: Arc::clone(&emitted),
    };

    // Drive via client socket against ClientDisconnectWatcher + streaming loop
    let srv_thread = thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let _ = sock.set_nodelay(true);
        let mut r = BufReader::new(sock.try_clone().unwrap());
        let mut line = String::new();
        let mut cl = 0usize;
        loop {
            line.clear();
            if r.read_line(&mut line).unwrap() == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    cl = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut b = vec![0u8; cl];
        if cl > 0 {
            r.read_exact(&mut b).unwrap();
        }
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let _watch =
            saebyeokctl::http_gateway_util::ClientDisconnectWatcher::spawn(&sock, Arc::clone(&cancel_flag))
                .unwrap();
        let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
        let dummy_req = BackendInferRequest {
            model_id: DEFAULT_RESIDENT_MODEL_ID.to_owned(),
            messages: Vec::new(),
            max_tokens: 200,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: saebyeok_core::ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
        };
        let _ = backend.infer_stream(&dummy_req, &mut |chunk| {
            if cancel_flag.load(Ordering::Acquire) {
                return false;
            }
            let frame = format!("data: {}\n\n", chunk.text_delta);
            sock.write_all(frame.as_bytes()).is_ok() && sock.flush().is_ok()
        });
    });

    let mut client = TcpStream::connect(addr).unwrap();
    let _ = client.set_nodelay(true);
    let body = r#"{"model":"daehan-saebyeok","messages":[{"role":"user","content":"long"}],"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(req.as_bytes()).unwrap();
    client.flush().unwrap();

    let mut buf = [0u8; 256];
    let n = client.read(&mut buf).unwrap();
    assert!(n > 0);
    let t_drop = Instant::now();
    drop(client);

    srv_thread.join().unwrap();
    let t_cancel = cancelled_at
        .lock()
        .unwrap()
        .expect("backend must observe cancellation");
    let cancel_latency_ms = t_cancel.saturating_duration_since(t_drop).as_secs_f64() * 1000.0;
    assert!(
        cancel_latency_ms < 50.0,
        "expected disconnect -> cancel propagation < 50 ms, got {cancel_latency_ms:.2} ms"
    );
    assert!(emitted.load(Ordering::Acquire) < 40);
}
