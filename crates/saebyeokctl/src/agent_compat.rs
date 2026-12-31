// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Standard agent-CLI HTTP wire protocols mounted inside `saebyeokctl serve-openai`:
//! - `POST /v1/messages` & `POST /v1/messages/count_tokens` (Anthropic Messages API)
//! - `POST /v1/responses` (delegated to [`crate::agent_compat_responses`])
//!
//! Supports multimodal `PNG` + Baseline `JPEG` + `BMP` + `PPM` + `sensory://<slot>`,
//! `<think>` & `<tool_call>` incremental SSE splitting, and `< 50 ms` disconnect cancellation.

use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use saebyeok_contract::OpenAiErrorCode;
use saebyeok_core::{
    json_escape_str, parse_json, parse_structured_tool_calls_with_policy, BackendChatMessage,
    BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse,
    BackendToolCall, BackendToolDef, JsonValue, RgbImage, StreamTokenChunk,
};

use crate::http_gateway_util::{
    validate_gateway_infer_request, write_http_json, ClientDisconnectWatcher,
};
use crate::openai_wire::{
    http_status_text, map_backend_error_to_wire, parse_checked_u32_tokens, parse_strict_chat_role,
    parse_tool_choice_policy, resolve_requested_model_id, sanitize_external_error_message,
    split_non_stream_reasoning, validate_http_json_body_bounds, OpenAiWireError,
    SseReasoningAndToolSplitter, DEFAULT_RESIDENT_MODEL_ID, MAX_OPENAI_BODY_BYTES,
};
use crate::vlm::wire_images::{
    decode_anthropic_image_block, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};

pub(crate) fn extract_text_from_blocks(val: &JsonValue) -> String {
    if let Some(s) = val.as_str() {
        return s.to_owned();
    }
    if let Some(arr) = val.as_array() {
        let mut parts = Vec::new();
        for block in arr {
            if let Some(s) = block.as_str() {
                parts.push(s.to_owned());
            } else if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                parts.push(t.to_owned());
            }
        }
        return parts.join("\n");
    }
    String::new()
}

pub(crate) fn parse_tool_input_json(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_owned();
    }
    match parse_json(trimmed) {
        Ok(val @ JsonValue::Object(_)) => val.to_json_string(),
        _ => "{}".to_owned(),
    }
}

pub(crate) fn normalize_response_tools(
    infer_req: &BackendInferRequest,
    resp: &mut BackendInferResponse,
) {
    if resp.tool_calls.is_empty()
        && (!infer_req.tools.is_empty()
            || resp.content.contains("<tool_call>")
            || resp.content.contains("<|tool_call|>"))
    {
        let (cleaned, parsed) = parse_structured_tool_calls_with_policy(
            &resp.content,
            &infer_req.tools,
            &infer_req.tool_choice,
        );
        if !parsed.is_empty() {
            resp.content = cleaned;
            resp.tool_calls = parsed;
            if resp.finish_reason != BackendFinishReason::Cancelled {
                resp.finish_reason = BackendFinishReason::ToolCalls;
            }
        }
    }
}

fn estimate_input_tokens(req: &BackendInferRequest) -> u32 {
    let mut total_bytes = 0usize;
    let mut total_img_tokens = 0usize;
    for m in &req.messages {
        total_bytes = total_bytes.saturating_add(m.content.len() + 8);
        for img in &m.images {
            let mh = img.height.div_ceil(32).max(1);
            let mw = img.width.div_ceil(32).max(1);
            total_img_tokens = total_img_tokens.saturating_add(mh.saturating_mul(mw));
        }
    }
    let est = total_bytes.div_ceil(4).saturating_add(total_img_tokens).max(1);
    est.min(u32::MAX as usize) as u32
}

/// Parse an Anthropic `/v1/messages` request with multimodal image blocks and strict bounds.
pub fn parse_anthropic_messages_request_v36(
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
    if let Some(sys_val) = root.get("system") {
        let sys_text = extract_text_from_blocks(sys_val);
        if !sys_text.trim().is_empty() {
            messages.push(BackendChatMessage::new(BackendChatRole::System, sys_text));
        }
    }

    let raw_msgs = root
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "request missing 'messages' array",
            )
        })?;

    let mut total_images = 0usize;
    for item in raw_msgs {
        let role = parse_strict_chat_role(item.get("role").and_then(JsonValue::as_str))?;

        match item.get("content") {
            Some(JsonValue::String(s)) => {
                messages.push(BackendChatMessage::new(role, s.clone()));
            }
            Some(JsonValue::Array(blocks)) => {
                // Preserve exact original block ordering between text/image segments and tool_result blocks!
                let mut cur_texts: Vec<String> = Vec::new();
                let mut cur_imgs: Vec<RgbImage> = Vec::new();
                let mut emitted_any = false;

                let flush_segment = |msgs: &mut Vec<BackendChatMessage>,
                                     texts: &mut Vec<String>,
                                     imgs: &mut Vec<RgbImage>,
                                     emitted: &mut bool| {
                    if !texts.is_empty() || !imgs.is_empty() {
                        let mut m = BackendChatMessage::new(role, texts.join("\n"));
                        m.images = std::mem::take(imgs);
                        texts.clear();
                        msgs.push(m);
                        *emitted = true;
                    }
                };

                for block in blocks {
                    let btype = block.get("type").and_then(JsonValue::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                cur_texts.push(t.to_owned());
                            }
                        }
                        "image" => {
                            if total_images >= MAX_IMAGES_PER_REQUEST {
                                return Err(OpenAiWireError::new(
                                    OpenAiErrorCode::InvalidRequest,
                                    format!(
                                        "request exceeds maximum allowed images per request ({MAX_IMAGES_PER_REQUEST})"
                                    ),
                                ));
                            }
                            let rgb = decode_anthropic_image_block(
                                block,
                                supports_vision,
                                sensory_ring_path,
                            )?;
                            total_images += 1;
                            cur_imgs.push(rgb);
                            cur_texts.push(VISION_PLACEHOLDER.to_owned());
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("toolu_0");
                            let name = block
                                .get("name")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("unknown");
                            let input_json = block
                                .get("input")
                                .map(JsonValue::to_json_string)
                                .unwrap_or_else(|| "{}".to_owned());
                            cur_texts.push(format!(
                                "<tool_call>{{\"id\":{},\"name\":{},\"arguments\":{input_json}}}</tool_call>",
                                json_escape_str(id),
                                json_escape_str(name),
                            ));
                        }
                        "tool_result" => {
                            flush_segment(
                                &mut messages,
                                &mut cur_texts,
                                &mut cur_imgs,
                                &mut emitted_any,
                            );
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(JsonValue::as_str)
                                .map(str::to_owned);
                            let is_err = matches!(block.get("is_error"), Some(JsonValue::Bool(true)));
                            let raw_content = block
                                .get("content")
                                .map(extract_text_from_blocks)
                                .unwrap_or_default();
                            let formatted = if is_err {
                                format!("[tool_error]: {raw_content}")
                            } else {
                                raw_content
                            };
                            let mut m = BackendChatMessage::new(BackendChatRole::Tool, formatted);
                            m.tool_call_id = tool_use_id;
                            messages.push(m);
                            emitted_any = true;
                        }
                        "thinking" => {}
                        other => {
                            return Err(OpenAiWireError::new(
                                OpenAiErrorCode::UnsupportedModality,
                                format!("unsupported Anthropic content block type '{other}'"),
                            ));
                        }
                    }
                }
                flush_segment(
                    &mut messages,
                    &mut cur_texts,
                    &mut cur_imgs,
                    &mut emitted_any,
                );
                if !emitted_any {
                    messages.push(BackendChatMessage::new(role, String::new()));
                }
            }
            Some(JsonValue::Null) | None => {
                messages.push(BackendChatMessage::new(role, String::new()));
            }
            Some(_) => {
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    "message content must be a string or array of content blocks",
                ));
            }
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

    let max_tokens = parse_checked_u32_tokens(&root, &["max_tokens"], 1024)?;
    let temperature = root
        .get("temperature")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    let top_p = root
        .get("top_p")
        .and_then(JsonValue::as_f64)
        .unwrap_or(1.0) as f32;
    let stream = matches!(root.get("stream"), Some(JsonValue::Bool(true)));
    let enable_thinking = root
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(JsonValue::as_str)
        .is_some_and(|s| s == "enabled");

    let mut stop_sequences = Vec::new();
    if let Some(arr) = root.get("stop_sequences").and_then(JsonValue::as_array) {
        for entry in arr {
            if let Some(s) = entry.as_str() {
                if !s.is_empty() {
                    stop_sequences.push(s.to_owned());
                }
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(arr) = root.get("tools").and_then(JsonValue::as_array) {
        for entry in arr {
            let name = entry
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let description = entry
                .get("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters_json = entry
                .get("input_schema")
                .or_else(|| entry.get("parameters"))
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
            stop_sequences,
            tools,
            tool_choice,
            seed: None,
            enable_thinking,
        },
        stream,
    ))
}

fn anthropic_stop_reason(reason: BackendFinishReason, tool_calls: &[BackendToolCall]) -> &'static str {
    if !tool_calls.is_empty() || reason == BackendFinishReason::ToolCalls {
        "tool_use"
    } else if reason == BackendFinishReason::Length {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn format_anthropic_message_json(msg_id: &str, resp: &BackendInferResponse) -> String {
    let (_reasoning, visible_content) = split_non_stream_reasoning(&resp.content);
    let mut blocks = Vec::new();
    if !visible_content.is_empty() || resp.tool_calls.is_empty() {
        blocks.push(format!(
            "{{\"type\":\"text\",\"text\":{}}}",
            json_escape_str(&visible_content)
        ));
    }
    for tc in &resp.tool_calls {
        let input_json = parse_tool_input_json(&tc.arguments_json);
        blocks.push(format!(
            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input_json}}}",
            json_escape_str(&tc.id),
            json_escape_str(&tc.name),
        ));
    }
    let stop_reason = anthropic_stop_reason(resp.finish_reason, &resp.tool_calls);
    format!(
        "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}",
        json_escape_str(msg_id),
        json_escape_str(&resp.model_id),
        blocks.join(","),
        json_escape_str(stop_reason),
        resp.prompt_tokens,
        resp.completion_tokens,
    )
}

fn write_anthropic_err(stream: &mut TcpStream, code: u16, status: &str, err_type: &str, msg: &str) {
    let safe_msg = sanitize_external_error_message(code, msg);
    let json = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        json_escape_str(err_type),
        json_escape_str(&safe_msg),
    );
    let _ = write_http_json(stream, code, status, &json);
}

/// Handle `POST /v1/messages/count_tokens` deterministically without running GPU decode.
pub(crate) fn handle_anthropic_count_tokens(
    stream: &mut TcpStream,
    body_str: &str,
    supports_vision: bool,
    default_model_id: &RwLock<String>,
    sensory_ring_path: Option<&Path>,
) -> Result<(), String> {
    let cur_default = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
    match parse_anthropic_messages_request_v36(
        body_str,
        &cur_default,
        supports_vision,
        sensory_ring_path,
    ) {
        Ok((infer_req, _)) => {
            let input_tokens = estimate_input_tokens(&infer_req);
            let json = format!("{{\"input_tokens\":{input_tokens}}}");
            let _ = write_http_json(stream, 200, "OK", &json);
        }
        Err(wire_err) => {
            write_anthropic_err(
                stream,
                wire_err.http_status,
                http_status_text(wire_err.http_status),
                "invalid_request_error",
                &wire_err.message,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_anthropic_messages_v36(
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
    let (infer_req, want_stream) = match parse_anthropic_messages_request_v36(
        body_str,
        &cur_default,
        supports_vision,
        sensory_ring_path,
    ) {
        Ok(v) => v,
        Err(wire_err) => {
            write_anthropic_err(
                stream,
                wire_err.http_status,
                http_status_text(wire_err.http_status),
                "invalid_request_error",
                &wire_err.message,
            );
            return Ok(());
        }
    };
    if let Err(err) = validate_gateway_infer_request(&infer_req) {
        let (_, code, status, _) = map_backend_error_to_wire(&err);
        write_anthropic_err(stream, code, status, "invalid_request_error", &err.to_string());
        return Ok(());
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let _watcher = ClientDisconnectWatcher::spawn(stream, Arc::clone(&cancel_flag));

    let seq = req_counter.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_saebyeok_{seq}");
    let est_in_tokens = estimate_input_tokens(&infer_req);

    if want_stream {
        let header = "HTTP/1.1 200 OK\r\n\
                      Content-Type: text/event-stream; charset=utf-8\r\n\
                      Cache-Control: no-cache\r\n\
                      Connection: close\r\n\r\n";
        if stream.write_all(header.as_bytes()).is_err() {
            return Ok(());
        }
        let start_ev = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{est_in_tokens},\"output_tokens\":0}}}}}}\n\n",
            json_escape_str(&msg_id),
            json_escape_str(&infer_req.model_id),
        );
        let blk_start = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
        if stream.write_all(start_ev.as_bytes()).is_err()
            || stream.write_all(blk_start.as_bytes()).is_err()
            || stream.flush().is_err()
        {
            return Ok(());
        }

        let mut write_failed = false;
        let mut splitter = SseReasoningAndToolSplitter::new();
        let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
            if cancel_flag.load(Ordering::Acquire) {
                return false;
            }
            let (_reasoning_delta, visible_delta) = splitter.push(&chunk.text_delta);
            if !visible_delta.is_empty() {
                let ev = format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                    json_escape_str(&visible_delta),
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
                    let (_rt, tail) = splitter.finish();
                    if !tail.is_empty() {
                        let ev = format!(
                            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                            json_escape_str(&tail),
                        );
                        let _ = stream.write_all(ev.as_bytes());
                    }
                    normalize_response_tools(&infer_req, &mut resp);
                    let blk_stop =
                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n";
                    if stream.write_all(blk_stop.as_bytes()).is_err() {
                        return Ok(());
                    }
                    for (idx, tc) in resp.tool_calls.iter().enumerate() {
                        let block_idx = idx + 1;
                        let input_json = parse_tool_input_json(&tc.arguments_json);
                        let t_start = format!(
                            "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{block_idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\n",
                            json_escape_str(&tc.id),
                            json_escape_str(&tc.name),
                        );
                        let t_delta = format!(
                            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n",
                            json_escape_str(&input_json),
                        );
                        let t_stop = format!(
                            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{block_idx}}}\n\n"
                        );
                        if stream.write_all(t_start.as_bytes()).is_err()
                            || stream.write_all(t_delta.as_bytes()).is_err()
                            || stream.write_all(t_stop.as_bytes()).is_err()
                        {
                            return Ok(());
                        }
                    }
                    let stop_reason = anthropic_stop_reason(resp.finish_reason, &resp.tool_calls);
                    let msg_delta = format!(
                        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}}}}\n\n",
                        json_escape_str(stop_reason),
                        resp.completion_tokens,
                    );
                    let msg_stop = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                    let _ = stream.write_all(msg_delta.as_bytes());
                    let _ = stream.write_all(msg_stop.as_bytes());
                    let _ = stream.flush();
                }
            }
            Err(err) => {
                if !write_failed && !cancel_flag.load(Ordering::Acquire) {
                    let (_, code, _, _) = map_backend_error_to_wire(&err);
                    let safe_msg = sanitize_external_error_message(code, &err.to_string());
                    let err_ev = format!(
                        "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":{}}}}}\n\n",
                        json_escape_str(&safe_msg),
                    );
                    let _ = stream.write_all(err_ev.as_bytes());
                    let _ = stream.flush();
                }
            }
        }
    } else {
        let mut noop = |_chunk: &StreamTokenChunk| !cancel_flag.load(Ordering::Acquire);
        match run_stream(&infer_req, &cancel_flag, &mut noop) {
            Ok(mut resp) => {
                if !cancel_flag.load(Ordering::Acquire) {
                    if resp.prompt_tokens == 0 {
                        resp.prompt_tokens = est_in_tokens;
                    }
                    normalize_response_tools(&infer_req, &mut resp);
                    let json = format_anthropic_message_json(&msg_id, &resp);
                    let _ = write_http_json(stream, 200, "OK", &json);
                }
            }
            Err(err) => {
                if !cancel_flag.load(Ordering::Acquire) {
                    let (_, code, status, _) = map_backend_error_to_wire(&err);
                    write_anthropic_err(stream, code, status, "api_error", &err.to_string());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_compat_responses::parse_openai_responses_request_v36;
    use saebyeok_core::encode_base64;

    #[test]
    fn anthropic_request_parses_jpeg_image_tool_result_is_error_and_preserves_block_order() {
        let img = RgbImage::from_raw_rgb24(8, 8, vec![90u8; 8 * 8 * 3]).unwrap();
        let jpg_b64 = encode_base64(&img.to_jpeg_bytes(90).unwrap());
        let body = format!(
            r#"{{
            "model": "daehan-saebyeok",
            "system": [{{"type": "text", "text": "You are 대한-새벽."}}],
            "messages": [
                {{"role": "user", "content": [
                    {{"type": "text", "text": "Before tool"}},
                    {{"type": "image", "source": {{"type": "base64", "media_type": "image/jpeg", "data": "{jpg_b64}"}}}},
                    {{"type": "tool_result", "tool_use_id": "toolu_1", "is_error": true, "content": "timeout"}},
                    {{"type": "text", "text": "After tool"}}
                ]}}
            ],
            "max_tokens": 256,
            "stream": true
        }}"#
        );
        let (req, stream) =
            parse_anthropic_messages_request_v36(&body, "daehan-saebyeok", true, None)
                .expect("parse anthropic");
        assert!(stream);
        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.messages[0].role, BackendChatRole::System);
        assert_eq!(req.messages[1].role, BackendChatRole::User);
        assert!(req.messages[1].content.contains("Before tool"));
        assert_eq!(req.messages[1].images.len(), 1);
        assert_eq!(req.messages[2].role, BackendChatRole::Tool);
        assert_eq!(req.messages[2].content, "[tool_error]: timeout");
        assert_eq!(req.messages[3].role, BackendChatRole::User);
        assert_eq!(req.messages[3].content, "After tool");
        req.validate().expect("valid");
    }

    #[test]
    fn openai_responses_parses_jpeg_input_image() {
        let img = RgbImage::from_raw_rgb24(8, 8, vec![45u8; 8 * 8 * 3]).unwrap();
        let jpg_uri = format!(
            "data:image/jpeg;base64,{}",
            encode_base64(&img.to_jpeg_bytes(90).unwrap())
        );
        let b = format!(
            r#"{{"model":"saebyeok-resident","input":[{{"role":"user","content":[{{"type":"input_text","text":"Inspect"}},{{"type":"input_image","image_url":"{jpg_uri}"}}]}}],"max_output_tokens":64}}"#
        );
        let (req, _) =
            parse_openai_responses_request_v36(&b, "daehan-saebyeok", true, None).expect("parse");
        assert_eq!(req.model_id, "daehan-saebyeok");
        assert_eq!(req.messages[0].images.len(), 1);
        assert!(req.messages[0].content.contains("Inspect"));
    }
}
