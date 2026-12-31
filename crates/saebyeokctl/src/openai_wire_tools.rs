// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! OpenAI/Anthropic/Responses tool-call & multimodal content wire helpers
//! (`#![forbid(unsafe_code)]`, `0` external crates):
//! - `parse_tool_choice_policy` (`"none"`, `"auto"`, `"required"`, named function/tool object)
//! - Multi-turn `assistant.tool_calls` restoration into `<tool_call>` blocks when `content` is `null`/empty
//! - Multimodal message content parser delegating `image_url`/`input_image` to `crate::vlm::wire_images`
//! - `SseReasoningAndToolSplitter` separating `<think>...</think>` and holding back `<tool_call>` blocks

use std::path::Path;

use saebyeok_contract::OpenAiErrorCode;
use saebyeok_core::{
    json_escape_str, parse_json, JsonValue, RgbImage, ThinkingStreamSplitter, ToolChoicePolicy,
    TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN, TOOL_CALL_OPEN_XML,
};

use crate::vlm::wire_images::{
    decode_wire_image_url, WireImageError, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};

/// Structured OpenAI wire error pairing canonical [`OpenAiErrorCode`] with HTTP status & message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiWireError {
    pub code: OpenAiErrorCode,
    pub wire_code_override: Option<&'static str>,
    pub http_status: u16,
    pub message: String,
}

impl OpenAiWireError {
    #[must_use]
    pub fn new(code: OpenAiErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            wire_code_override: None,
            http_status: code.http_status(),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn with_status(code: OpenAiErrorCode, http_status: u16, message: impl Into<String>) -> Self {
        Self {
            code,
            wire_code_override: None,
            http_status,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn with_wire_code(
        code: OpenAiErrorCode,
        http_status: u16,
        wire_code: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            wire_code_override: Some(wire_code),
            http_status,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn effective_code_str(&self) -> &'static str {
        self.wire_code_override.unwrap_or_else(|| self.code.as_str())
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
            json_escape_str(&self.message),
            json_escape_str(error_type_for_code(self.code)),
            json_escape_str(self.effective_code_str()),
        )
    }
}

impl From<WireImageError> for OpenAiWireError {
    fn from(err: WireImageError) -> Self {
        Self {
            code: err.code,
            wire_code_override: err.wire_code_override,
            http_status: err.http_status,
            message: err.message,
        }
    }
}

/// Canonical OpenAI error `type` string paired with [`OpenAiErrorCode`].
#[must_use]
pub const fn error_type_for_code(code: OpenAiErrorCode) -> &'static str {
    match code {
        OpenAiErrorCode::ContextLengthExceeded
        | OpenAiErrorCode::InvalidRequest
        | OpenAiErrorCode::UnsupportedModality => "invalid_request_error",
        OpenAiErrorCode::ModelNotFound => "not_found_error",
        OpenAiErrorCode::CapacityExhausted | OpenAiErrorCode::DaemonUnavailable => "server_error",
    }
}

/// Format canonical OpenAI error JSON `{"error":{"message":...,"type":...,"code":"<code_str>"}}`.
#[must_use]
pub fn format_wire_error_json(code: OpenAiErrorCode, message: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
        json_escape_str(message),
        json_escape_str(error_type_for_code(code)),
        json_escape_str(code.as_str()),
    )
}

/// Parse OpenAI / Anthropic / Responses `tool_choice` into [`ToolChoicePolicy`].
pub fn parse_tool_choice_policy(
    val: Option<&JsonValue>,
) -> Result<ToolChoicePolicy, OpenAiWireError> {
    let Some(v) = val else {
        return Ok(ToolChoicePolicy::Auto);
    };
    match v {
        JsonValue::Null => Ok(ToolChoicePolicy::Auto),
        JsonValue::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(ToolChoicePolicy::Auto),
            "none" => Ok(ToolChoicePolicy::None),
            "required" | "any" => Ok(ToolChoicePolicy::Required),
            other => Err(OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                format!("unsupported tool_choice string '{other}' (expected none|auto|required)"),
            )),
        },
        JsonValue::Object(map) => {
            let kind = map
                .get("type")
                .and_then(JsonValue::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default();
            match kind.as_str() {
                "auto" => Ok(ToolChoicePolicy::Auto),
                "none" => Ok(ToolChoicePolicy::None),
                "required" | "any" => Ok(ToolChoicePolicy::Required),
                "function" | "tool" | "" => {
                    let name = map
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(JsonValue::as_str)
                        .or_else(|| map.get("name").and_then(JsonValue::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            OpenAiWireError::new(
                                OpenAiErrorCode::InvalidRequest,
                                "tool_choice object requires non-empty function/tool 'name'",
                            )
                        })?;
                    Ok(ToolChoicePolicy::Named(name.to_owned()))
                }
                other => Err(OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    format!("unsupported tool_choice object type '{other}'"),
                )),
            }
        }
        _ => Err(OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            "tool_choice must be a string, object, or null",
        )),
    }
}

/// Restore multi-turn OpenAI `assistant` message `tool_calls` array into canonical
/// `<tool_call>{"id":...,"name":...,"arguments":...}</tool_call>` blocks inside `content`
/// (including when `content` is `null` or empty).
pub fn restore_assistant_tool_calls_content(
    mut content: String,
    tool_calls_val: Option<&JsonValue>,
) -> Result<String, OpenAiWireError> {
    let Some(tc_val) = tool_calls_val else {
        return Ok(content);
    };
    if matches!(tc_val, JsonValue::Null) {
        return Ok(content);
    }
    let arr = tc_val.as_array().ok_or_else(|| {
        OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            "assistant 'tool_calls' field must be an array",
        )
    })?;
    if arr.is_empty() {
        return Ok(content);
    }

    let mut blocks = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "each assistant tool_calls entry must be a JSON object",
            )
        })?;
        let id = obj
            .get("id")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("call_{}", idx + 1), str::to_owned);
        let func = obj
            .get("function")
            .and_then(JsonValue::as_object)
            .unwrap_or(obj);
        let name = func
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    "assistant tool_calls entry missing non-empty function 'name'",
                )
            })?;
        let args_json = match func.get("arguments") {
            Some(JsonValue::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    "{}".to_owned()
                } else if parse_json(trimmed).is_ok() {
                    trimmed.to_owned()
                } else {
                    json_escape_str(trimmed)
                }
            }
            Some(val) => val.to_json_string(),
            None => "{}".to_owned(),
        };
        blocks.push(format!(
            "<tool_call>{{\"id\":{},\"name\":{},\"arguments\":{args_json}}}</tool_call>",
            json_escape_str(&id),
            json_escape_str(name),
        ));
    }

    if !content.is_empty() && !content.ends_with('\n') {
        content.push('\n');
    }
    content.push_str(&blocks.join("\n"));
    Ok(content)
}

/// Parse an OpenAI chat message `content` field (string, `null`, or multimodal array of parts),
/// enforcing the request-wide [`MAX_IMAGES_PER_REQUEST`] cap before decoding each image.
pub(crate) fn parse_chat_message_content_bounded(
    val: &JsonValue,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
    total_images: &mut usize,
) -> Result<(String, Vec<RgbImage>), OpenAiWireError> {
    match val {
        JsonValue::String(s) => Ok((s.clone(), Vec::new())),
        JsonValue::Null => Ok((String::new(), Vec::new())),
        JsonValue::Array(parts) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !s.is_empty() {
                        texts.push(s.to_owned());
                    }
                    continue;
                }
                let Some(kind) = part.get("type").and_then(JsonValue::as_str) else {
                    return Err(OpenAiWireError::new(
                        OpenAiErrorCode::UnsupportedModality,
                        "content part missing required 'type' field",
                    ));
                };
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(txt) = part.get("text").and_then(JsonValue::as_str) {
                            if !txt.is_empty() {
                                texts.push(txt.to_owned());
                            }
                        }
                    }
                    "image_url" | "input_image" => {
                        if *total_images >= MAX_IMAGES_PER_REQUEST {
                            return Err(OpenAiWireError::new(
                                OpenAiErrorCode::InvalidRequest,
                                format!(
                                    "request exceeds maximum allowed images per request ({MAX_IMAGES_PER_REQUEST})"
                                ),
                            ));
                        }
                        let url = part
                            .get("image_url")
                            .and_then(|v| {
                                v.as_str()
                                    .or_else(|| v.get("url").and_then(JsonValue::as_str))
                            })
                            .or_else(|| part.get("url").and_then(JsonValue::as_str))
                            .ok_or_else(|| {
                                OpenAiWireError::new(
                                    OpenAiErrorCode::InvalidRequest,
                                    "image_url content part missing string 'url'",
                                )
                            })?;
                        let rgb = decode_wire_image_url(url, supports_vision, sensory_ring_path)?;
                        *total_images += 1;
                        images.push(rgb);
                        texts.push(VISION_PLACEHOLDER.to_owned());
                    }
                    other => {
                        return Err(OpenAiWireError::new(
                            OpenAiErrorCode::UnsupportedModality,
                            format!("unsupported content modality part type '{other}'"),
                        ));
                    }
                }
            }
            Ok((texts.join("\n"), images))
        }
        _ => Err(OpenAiWireError::new(
            OpenAiErrorCode::UnsupportedModality,
            "message content must be a string, null, or array of text/image parts",
        )),
    }
}

/// Parse an OpenAI chat message `content` field (string, `null`, or multimodal array of parts).
pub fn parse_chat_message_content(
    val: &JsonValue,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<(String, Vec<RgbImage>), OpenAiWireError> {
    let mut total_images = 0usize;
    parse_chat_message_content_bounded(val, supports_vision, sensory_ring_path, &mut total_images)
}

/// Incremental SSE splitter combining [`ThinkingStreamSplitter`] with `<tool_call>` holdback.
#[derive(Debug, Clone, Default)]
pub struct SseReasoningAndToolSplitter {
    thinking: ThinkingStreamSplitter,
    tool_pending: String,
    inside_tool_tag: Option<&'static str>,
    accumulated_reasoning: String,
}

impl SseReasoningAndToolSplitter {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            thinking: ThinkingStreamSplitter::new(),
            tool_pending: String::new(),
            inside_tool_tag: None,
            accumulated_reasoning: String::new(),
        }
    }

    #[inline]
    fn longest_open_prefix(s: &str) -> usize {
        for tag in [TOOL_CALL_OPEN_XML, TOOL_CALL_OPEN] {
            let max_p = s.len().min(tag.len().saturating_sub(1));
            for len in (1..=max_p).rev() {
                if s.is_char_boundary(s.len() - len) && tag.starts_with(&s[s.len() - len..]) {
                    return len;
                }
            }
        }
        0
    }

    fn filter_tool_calls(&mut self, text: &str, out_content: &mut String) {
        if text.is_empty() {
            return;
        }
        self.tool_pending.push_str(text);
        loop {
            if let Some(close_tag) = self.inside_tool_tag {
                if let Some(pos) = self.tool_pending.find(close_tag) {
                    self.tool_pending.drain(..pos + close_tag.len());
                    self.inside_tool_tag = None;
                    continue;
                }
                let keep = close_tag.len().saturating_sub(1);
                if self.tool_pending.len() > keep {
                    let mut cut = self.tool_pending.len() - keep;
                    while cut > 0 && !self.tool_pending.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    self.tool_pending.drain(..cut);
                }
                break;
            }
            let earliest = match (
                self.tool_pending.find(TOOL_CALL_OPEN_XML),
                self.tool_pending.find(TOOL_CALL_OPEN),
            ) {
                (Some(a), Some(b)) if a <= b => Some((a, TOOL_CALL_OPEN_XML.len(), TOOL_CALL_CLOSE)),
                (Some(_), Some(b)) => Some((b, TOOL_CALL_OPEN.len(), TOOL_CALL_CLOSE_ALT)),
                (Some(a), None) => Some((a, TOOL_CALL_OPEN_XML.len(), TOOL_CALL_CLOSE)),
                (None, Some(b)) => Some((b, TOOL_CALL_OPEN.len(), TOOL_CALL_CLOSE_ALT)),
                (None, None) => None,
            };
            if let Some((pos, open_len, close_tag)) = earliest {
                out_content.push_str(&self.tool_pending[..pos]);
                self.tool_pending.drain(..pos + open_len);
                self.inside_tool_tag = Some(close_tag);
                continue;
            }
            let emit_len =
                self.tool_pending.len() - Self::longest_open_prefix(&self.tool_pending);
            if emit_len > 0 {
                out_content.push_str(&self.tool_pending[..emit_len]);
                self.tool_pending.drain(..emit_len);
            }
            break;
        }
    }

    /// Push one streamed text delta and return `(reasoning_delta, visible_content_delta)`.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        let split = self.thinking.push_chunk(delta);
        if !split.reasoning.is_empty() {
            self.accumulated_reasoning.push_str(&split.reasoning);
        }
        let mut content = String::new();
        self.filter_tool_calls(&split.content, &mut content);
        (split.reasoning, content)
    }

    /// Flush buffered partial tags at stream EOF (`(reasoning_tail, visible_content_tail)`).
    pub fn finish(&mut self) -> (String, String) {
        let tail = self.thinking.finish();
        if !tail.reasoning.is_empty() {
            self.accumulated_reasoning.push_str(&tail.reasoning);
        }
        let mut content = String::new();
        self.filter_tool_calls(&tail.content, &mut content);
        if self.inside_tool_tag.is_none() && !self.tool_pending.is_empty() {
            content.push_str(&self.tool_pending);
            self.tool_pending.clear();
        }
        (tail.reasoning, content)
    }

    #[must_use]
    pub fn accumulated_reasoning(&self) -> &str {
        &self.accumulated_reasoning
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_splitter_separates_thinking_and_withholds_raw_tool_call_tags() {
        let mut sp = SseReasoningAndToolSplitter::new();
        let mut r_acc = String::new();
        let mut c_acc = String::new();
        for chunk in [
            "<thi",
            "nk>추론 중",
            "</think>안녕하세",
            "요 <tool_",
            "call>{\"name\":\"ping\",\"arguments\":{}}</tool_",
            "call>완료",
        ] {
            let (r, c) = sp.push(chunk);
            r_acc.push_str(&r);
            c_acc.push_str(&c);
        }
        let (rt, ct) = sp.finish();
        r_acc.push_str(&rt);
        c_acc.push_str(&ct);
        assert_eq!(r_acc, "추론 중");
        assert_eq!(c_acc, "안녕하세요 완료");
        assert!(!c_acc.contains("<tool_call>"));
    }
}
