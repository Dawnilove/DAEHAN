// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! OpenAI Responses API (`POST /v1/responses`) mounted inside `saebyeokctl serve-openai`
//! (`#![forbid(unsafe_code)]`, `0` external crates, `0` cloud fallback):
//! - Unified body/depth bounds, `u32::try_from` token bounds, strict role validation, `tool_choice`
//! - Multimodal `PNG` + Baseline `JPEG` + `BMP` + `PPM` + `sensory://<slot>` (`DHSENS02`)
//! - Full SSE event state machine (`response.created`, `response.output_item.*`,
//!   `response.content_part.*`, `response.output_text.*`, `response.function_call_arguments.*`,
//!   `response.completed` / `response.failed`) with `<think>` & `<tool_call>` holdback
//! - `< 50 ms` client TCP disconnect cancellation propagation.

use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use saebyeok_contract::OpenAiErrorCode;
use saebyeok_core::{
    json_escape_str, parse_json, BackendChatMessage, BackendChatRole, BackendError,
    BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendToolDef, JsonValue,
    StreamTokenChunk,
};

use crate::agent_compat::{
    extract_text_from_blocks, normalize_response_tools, parse_tool_input_json,
};
use crate::http_gateway_util::{
    unix_epoch_secs, validate_gateway_infer_request, write_http_json, ClientDisconnectWatcher,
};
use crate::openai_wire::{
    http_status_text, map_backend_error_to_wire, parse_checked_u32_tokens, parse_strict_chat_role,
    parse_tool_choice_policy, resolve_requested_model_id, sanitize_external_error_message,
    split_non_stream_reasoning, validate_http_json_body_bounds, OpenAiWireError,
    SseReasoningAndToolSplitter, DEFAULT_RESIDENT_MODEL_ID, MAX_OPENAI_BODY_BYTES,
};
use crate::vlm::wire_images::{
    decode_wire_image_url, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};

/// Parse a `POST /v1/responses` JSON payload into `(BackendInferRequest, stream)`.
pub fn parse_openai_responses_request_v36(
    body: &str,
    default_model_id: &str,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<(BackendInferRequest, bool), OpenAiWireError> {
    validate_http_json_body_bounds(body, supports_vision)?;
    let root = parse_json(body).map_err(|e| {
        OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("invalid JSON request body: {e}"),
        )
    })?;
    let model_id = resolve_requested_model_id(
        root.get("model").and_then(JsonValue::as_str),
        default_model_id,
    );

    let mut messages = Vec::new();
    if let Some(inst) = root.get("instructions").and_then(JsonValue::as_str) {
        if !inst.trim().is_empty() {
            messages.push(BackendChatMessage::new(
                BackendChatRole::System,
                inst.to_owned(),
            ));
        }
    }

    let mut total_images = 0usize;
    match root.get("input") {
        Some(JsonValue::String(s)) => {
            messages.push(BackendChatMessage::new(BackendChatRole::User, s.clone()));
        }
        Some(JsonValue::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    messages.push(BackendChatMessage::new(BackendChatRole::User, s.to_owned()));
                    continue;
                }
                let item_type = item.get("type").and_then(JsonValue::as_str).unwrap_or("");
                if item_type == "function_call_output" {
                    let call_id = item
                        .get("call_id")
                        .and_then(JsonValue::as_str)
                        .map(str::to_owned);
                    let output_str = match item.get("output") {
                        Some(JsonValue::String(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => String::new(),
                    };
                    let mut m = BackendChatMessage::new(BackendChatRole::Tool, output_str);
                    m.tool_call_id = call_id;
                    messages.push(m);
                    continue;
                }
                if item_type == "function_call" {
                    let name = item
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown");
                    let args = item
                        .get("arguments")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("{}");
                    let call_id = item
                        .get("call_id")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("call_0");
                    let content = format!(
                        "<tool_call>{{\"id\":{},\"name\":{},\"arguments\":{}}}</tool_call>",
                        json_escape_str(call_id),
                        json_escape_str(name),
                        parse_tool_input_json(args),
                    );
                    messages.push(BackendChatMessage::new(BackendChatRole::Assistant, content));
                    continue;
                }
                let role = parse_strict_chat_role(item.get("role").and_then(JsonValue::as_str))?;
                let (content, images) = match item.get("content") {
                    Some(JsonValue::String(s)) => (s.clone(), Vec::new()),
                    Some(JsonValue::Array(blocks)) => {
                        let mut parts = Vec::new();
                        let mut imgs = Vec::new();
                        for block in blocks {
                            if let Some(s) = block.as_str() {
                                parts.push(s.to_owned());
                                continue;
                            }
                            let btype =
                                block.get("type").and_then(JsonValue::as_str).unwrap_or("");
                            if matches!(btype, "input_image" | "image_url") {
                                if total_images >= MAX_IMAGES_PER_REQUEST {
                                    return Err(OpenAiWireError::new(
                                        OpenAiErrorCode::InvalidRequest,
                                        format!(
                                            "request exceeds maximum allowed images per request ({MAX_IMAGES_PER_REQUEST})"
                                        ),
                                    ));
                                }
                                let url = block
                                    .get("image_url")
                                    .and_then(|v| {
                                        v.as_str()
                                            .or_else(|| v.get("url").and_then(JsonValue::as_str))
                                    })
                                    .or_else(|| block.get("url").and_then(JsonValue::as_str))
                                    .ok_or_else(|| {
                                        OpenAiWireError::new(
                                            OpenAiErrorCode::InvalidRequest,
                                            "input_image content block missing string 'image_url'",
                                        )
                                    })?;
                                let rgb = decode_wire_image_url(
                                    url,
                                    supports_vision,
                                    sensory_ring_path,
                                )?;
                                total_images += 1;
                                imgs.push(rgb);
                                parts.push(VISION_PLACEHOLDER.to_owned());
                            } else if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                parts.push(t.to_owned());
                            }
                        }
                        (parts.join("\n"), imgs)
                    }
                    Some(other) => (extract_text_from_blocks(other), Vec::new()),
                    None => (String::new(), Vec::new()),
                };
                let mut msg = BackendChatMessage::new(role, content);
                msg.images = images;
                messages.push(msg);
            }
        }
        None => {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "request missing 'input' string or array",
            ));
        }
        Some(_) => {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "'input' must be a string or array",
            ));
        }
    }
    if body.len() > MAX_OPENAI_BODY_BYTES && total_images == 0 {
        return Err(OpenAiWireError::with_status(
            OpenAiErrorCode::InvalidRequest,
            413,
            format!(
                "text-only request body ({} B) exceeds {} B (8 MiB) limit",
                body.len(),
                MAX_OPENAI_BODY_BYTES
            ),
        ));
    }

    let max_tokens =
        parse_checked_u32_tokens(&root, &["max_output_tokens", "max_tokens"], 1024)?;
    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = root
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(1.0) as f32;
    let stream = matches!(root.get("stream"), Some(JsonValue::Bool(true)));

    let mut tools = Vec::new();
    if let Some(arr) = root.get("tools").and_then(JsonValue::as_array) {
        for entry in arr {
            let func = entry.get("function").unwrap_or(entry);
            let name = func
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let description = func
                .get("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters_json = func
                .get("parameters")
                .map(JsonValue::to_json_string)
                .unwrap_or_else(|| "{}".to_owned());
            if !name.is_empty() {
                tools.push(BackendToolDef {
                    name,
                    description,
                    parameters_json,
                });
            }
        }
    }
    let tool_choice = parse_tool_choice_policy(root.get("tool_choice"))?;

    Ok((
        BackendInferRequest {
            model_id,
            messages,
            max_tokens,
            temperature,
            top_p,
            stop_sequences: Vec::new(),
            tools,
            tool_choice,
            seed: None,
            enable_thinking: false,
        },
        stream,
    ))
}

fn format_openai_response_json(
    resp_id: &str,
    msg_id: &str,
    created_at: u64,
    resp: &BackendInferResponse,
) -> String {
    let status = match resp.finish_reason {
        BackendFinishReason::Length => "incomplete",
        BackendFinishReason::Cancelled => "cancelled",
        _ => "completed",
    };
    let incomplete_details = if resp.finish_reason == BackendFinishReason::Length {
        "{\"reason\":\"max_output_tokens\"}"
    } else {
        "null"
    };
    let (_, visible_content) = split_non_stream_reasoning(&resp.content);
    let mut output_items = vec![format!(
        "{{\"id\":{},\"type\":\"message\",\"status\":{},\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":{},\"annotations\":[]}}]}}",
        json_escape_str(msg_id),
        json_escape_str(status),
        json_escape_str(&visible_content),
    )];
    for (idx, tc) in resp.tool_calls.iter().enumerate() {
        let fc_id = format!("fc_{resp_id}_{idx}");
        output_items.push(format!(
            "{{\"id\":{},\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":{},\"name\":{},\"arguments\":{}}}",
            json_escape_str(&fc_id),
            json_escape_str(&tc.id),
            json_escape_str(&tc.name),
            json_escape_str(&tc.arguments_json),
        ));
    }
    let total_tokens = resp.prompt_tokens.saturating_add(resp.completion_tokens);
    format!(
        "{{\"id\":{},\"object\":\"response\",\"created_at\":{created_at},\"status\":{},\"incomplete_details\":{incomplete_details},\"model\":{},\"output\":[{}],\"output_text\":{},\"usage\":{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{total_tokens}}}}}",
        json_escape_str(resp_id),
        json_escape_str(status),
        json_escape_str(&resp.model_id),
        output_items.join(","),
        json_escape_str(&visible_content),
        resp.prompt_tokens,
        resp.completion_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_openai_responses_v36(
    stream: &mut TcpStream,
    body_str: &str,
    supports_vision: bool,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    sensory_ring_path: Option<&Path>,
    run_stream: &dyn Fn(
        &BackendInferRequest,
        &AtomicBool,
        &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError>,
) -> Result<(), String> {
    let cur_default = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
    let (infer_req, want_stream) = match parse_openai_responses_request_v36(
        body_str,
        &cur_default,
        supports_vision,
        sensory_ring_path,
    ) {
        Ok(v) => v,
        Err(wire_err) => {
            let _ = write_http_json(
                stream,
                wire_err.http_status,
                http_status_text(wire_err.http_status),
                &wire_err.to_json(),
            );
            return Ok(());
        }
    };
    if let Err(err) = validate_gateway_infer_request(&infer_req) {
        let (_, code, status, json) = map_backend_error_to_wire(&err);
        let _ = write_http_json(stream, code, status, &json);
        return Ok(());
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let _watcher = ClientDisconnectWatcher::spawn(stream, Arc::clone(&cancel_flag));

    let seq = req_counter.fetch_add(1, Ordering::Relaxed);
    let created_at = unix_epoch_secs();
    let resp_id = format!("resp_saebyeok_{seq}");
    let msg_id = format!("msg_saebyeok_{seq}");

    if want_stream {
        let header = "HTTP/1.1 200 OK\r\n\
                      Content-Type: text/event-stream; charset=utf-8\r\n\
                      Cache-Control: no-cache\r\n\
                      Connection: close\r\n\r\n";
        let msg_id_js = json_escape_str(&msg_id);
        let created_ev = format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":{},\"object\":\"response\",\"created_at\":{created_at},\"status\":\"in_progress\",\"model\":{},\"output\":[]}}}}\n\n\
             event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{{\"id\":{msg_id_js},\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}}}\n\n\
             event: response.content_part.added\ndata: {{\"type\":\"response.content_part.added\",\"item_id\":{msg_id_js},\"output_index\":0,\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}}}\n\n",
            json_escape_str(&resp_id),
            json_escape_str(&infer_req.model_id),
        );
        let (mut sse_started, mut write_failed) = (false, false);
        let mut splitter = SseReasoningAndToolSplitter::new();

        let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
            if cancel_flag.load(Ordering::Acquire) {
                return false;
            }
            if !sse_started {
                if stream.write_all(header.as_bytes()).is_err()
                    || stream.write_all(created_ev.as_bytes()).is_err()
                    || stream.flush().is_err()
                {
                    write_failed = true;
                    cancel_flag.store(true, Ordering::Release);
                    return false;
                }
                sse_started = true;
            }
            let (_reasoning_delta, safe_delta) = splitter.push(&chunk.text_delta);
            if !safe_delta.is_empty() {
                let ev = format!(
                    "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":{msg_id_js},\"output_index\":0,\"content_index\":0,\"delta\":{}}}\n\n",
                    json_escape_str(&safe_delta),
                );
                if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    cancel_flag.store(true, Ordering::Release);
                    return false;
                }
            }
            true
        };

        match run_stream(&infer_req, &cancel_flag, &mut stream_cb) {
            Ok(mut resp) => {
                if !write_failed && !cancel_flag.load(Ordering::Acquire) {
                    if !sse_started
                        && (stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(created_ev.as_bytes()).is_err())
                    {
                        return Ok(());
                    }
                    let (_rt, tail) = splitter.finish();
                    if !tail.is_empty() {
                        let ev = format!(
                            "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":{msg_id_js},\"output_index\":0,\"content_index\":0,\"delta\":{}}}\n\n",
                            json_escape_str(&tail),
                        );
                        let _ = stream.write_all(ev.as_bytes());
                    }
                    normalize_response_tools(&infer_req, &mut resp);
                    let (_, visible_content) = split_non_stream_reasoning(&resp.content);
                    let done_ev = format!(
                        "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"item_id\":{msg_id_js},\"output_index\":0,\"content_index\":0,\"text\":{}}}\n\n\
                         event: response.content_part.done\ndata: {{\"type\":\"response.content_part.done\",\"item_id\":{msg_id_js},\"output_index\":0,\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":{},\"annotations\":[]}}}}\n\n\
                         event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{{\"id\":{msg_id_js},\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":{},\"annotations\":[]}}]}}}}\n\n",
                        json_escape_str(&visible_content),
                        json_escape_str(&visible_content),
                        json_escape_str(&visible_content),
                    );
                    let _ = stream.write_all(done_ev.as_bytes());
                    for (idx, tc) in resp.tool_calls.iter().enumerate() {
                        let out_idx = idx + 1;
                        let fc_id = format!("fc_{resp_id}_{idx}");
                        let fc_ev = format!(
                            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":{out_idx},\"item\":{{\"id\":{},\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":{},\"name\":{},\"arguments\":\"\"}}}}\n\n\
                             event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":{},\"output_index\":{out_idx},\"delta\":{}}}\n\n\
                             event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"item_id\":{},\"output_index\":{out_idx},\"arguments\":{}}}\n\n\
                             event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":{out_idx},\"item\":{{\"id\":{},\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":{},\"name\":{},\"arguments\":{}}}}}\n\n",
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.id),
                            json_escape_str(&tc.name),
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.arguments_json),
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.arguments_json),
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.id),
                            json_escape_str(&tc.name),
                            json_escape_str(&tc.arguments_json),
                        );
                        let _ = stream.write_all(fc_ev.as_bytes());
                    }
                    let final_resp =
                        format_openai_response_json(&resp_id, &msg_id, created_at, &resp);
                    let completed_ev = format!(
                        "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{final_resp}}}\n\n"
                    );
                    let _ = stream.write_all(completed_ev.as_bytes());
                    let _ = stream.flush();
                }
            }
            Err(err) => {
                if !write_failed && !cancel_flag.load(Ordering::Acquire) {
                    let (_, code, status, json) = map_backend_error_to_wire(&err);
                    if !sse_started {
                        let _ = write_http_json(stream, code, status, &json);
                    } else {
                        let safe_msg = sanitize_external_error_message(code, &err.to_string());
                        let err_ev = format!(
                            "event: response.failed\ndata: {{\"type\":\"response.failed\",\"response\":{{\"id\":{},\"object\":\"response\",\"created_at\":{created_at},\"status\":\"failed\",\"model\":{},\"error\":{{\"code\":\"server_error\",\"message\":{}}}}}}}\n\n",
                            json_escape_str(&resp_id),
                            json_escape_str(&infer_req.model_id),
                            json_escape_str(&safe_msg),
                        );
                        let _ = stream.write_all(err_ev.as_bytes());
                        let _ = stream.flush();
                    }
                }
            }
        }
    } else {
        let mut noop = |_chunk: &StreamTokenChunk| !cancel_flag.load(Ordering::Acquire);
        match run_stream(&infer_req, &cancel_flag, &mut noop) {
            Ok(mut resp) => {
                if !cancel_flag.load(Ordering::Acquire) {
                    normalize_response_tools(&infer_req, &mut resp);
                    let json = format_openai_response_json(&resp_id, &msg_id, created_at, &resp);
                    let _ = write_http_json(stream, 200, "OK", &json);
                }
            }
            Err(err) => {
                if !cancel_flag.load(Ordering::Acquire) {
                    let (_, code, status, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(stream, code, status, &json);
                }
            }
        }
    }
    Ok(())
}
