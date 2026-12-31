// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-turn Qwen3.6 ChatML formatter and structured tool-call codec (`v3.6`, `0` unsafe,
//! `0` OS I/O, `0` external crates):
//! - JSON `<tool_call>` / `<|tool_call|>` decoding with `"id"` preservation & strict JSON `arguments` syntax validation
//! - Qwen3.6 XML `<tool_call><function=NAME><parameter=KEY>VAL</parameter>...</function></tool_call>`
//! - `ToolChoicePolicy` enforcement blocking fabricated `"saebyeok_exec"` on declared tools or malformed JSON/XML

use std::collections::BTreeMap;

use crate::backend_port::{
    BackendChatMessage, BackendChatRole, BackendToolCall, BackendToolDef, ToolChoicePolicy,
};
use crate::json_mini::{json_escape_into, parse_json, validate_json_syntax, JsonValue};

/// Canonical ChatML turn start marker.
pub const CHATML_IM_START: &str = "<|im_start|>";
/// Canonical ChatML turn end marker.
pub const CHATML_IM_END: &str = "<|im_end|>";
/// Canonical legacy/pipe tool-call opening tag.
pub const TOOL_CALL_OPEN: &str = "<|tool_call|>";
/// Canonical Qwen3.6 XML tool-call opening tag.
pub const TOOL_CALL_OPEN_XML: &str = "<tool_call>";
/// Canonical tool-call closing tag.
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// Alternative pipe-delimited tool-call closing tag.
pub const TOOL_CALL_CLOSE_ALT: &str = "</|tool_call|>";
/// Canonical Qwen3.6 tool response opening tag prefix.
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
/// Canonical Qwen3.6 tool response closing tag.
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";

#[inline]
fn find_next_tool_call_open(text: &str) -> Option<(usize, usize)> {
    let a = text.find(TOOL_CALL_OPEN).map(|i| (i, TOOL_CALL_OPEN.len()));
    let b = text
        .find(TOOL_CALL_OPEN_XML)
        .map(|i| (i, TOOL_CALL_OPEN_XML.len()));
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

#[inline]
fn find_next_tool_call_close(text: &str) -> Option<(usize, usize)> {
    let a = text.find(TOOL_CALL_CLOSE).map(|i| (i, TOOL_CALL_CLOSE.len()));
    let b = text
        .find(TOOL_CALL_CLOSE_ALT)
        .map(|i| (i, TOOL_CALL_CLOSE_ALT.len()));
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn parse_json_tool_call(inner: &str, default_id: &str) -> Option<BackendToolCall> {
    let JsonValue::Object(map) = parse_json(inner).ok()? else {
        return None;
    };
    let target_obj = map
        .get("function")
        .and_then(JsonValue::as_object)
        .unwrap_or(&map);
    let name = target_obj.get("name").and_then(JsonValue::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    let id = map
        .get("id")
        .and_then(JsonValue::as_str)
        .or_else(|| target_obj.get("id").and_then(JsonValue::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_id)
        .to_owned();
    let arguments_json = match target_obj.get("arguments") {
        Some(JsonValue::String(s)) => {
            if s.trim().is_empty() {
                "{}".to_owned()
            } else if validate_json_syntax(s).is_ok() {
                s.clone()
            } else {
                return None;
            }
        }
        Some(val) => val.to_json_string(),
        None => "{}".to_owned(),
    };
    Some(BackendToolCall {
        id,
        name: name.to_owned(),
        arguments_json,
    })
}

fn parse_xml_param_value(raw: &str) -> JsonValue {
    let trimmed = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    let trimmed = trimmed
        .strip_suffix("\r\n")
        .or_else(|| trimmed.strip_suffix('\n'))
        .unwrap_or(trimmed);
    let probe = trimmed.trim();
    if probe.is_empty() {
        return JsonValue::String(String::new());
    }
    if matches!(probe, "true" | "false" | "null")
        || probe.starts_with('{')
        || probe.starts_with('[')
        || probe
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_digit() || b == b'-')
    {
        if let Ok(parsed) = parse_json(probe) {
            return parsed;
        }
    }
    JsonValue::String(trimmed.to_owned())
}

/// Parse a single Qwen3.6 XML `<function=NAME><parameter=KEY>VAL</parameter>...</function>` body
/// into a canonical [`BackendToolCall`] with deterministic sorted JSON object `arguments_json`.
#[must_use]
pub fn parse_qwen_xml_tool_call(inner: &str, default_id: &str) -> Option<BackendToolCall> {
    let trimmed = inner.trim();
    let fn_start = trimmed.find("<function=")?;
    let after_fn = &trimmed[fn_start + "<function=".len()..];
    let gt_idx = after_fn.find('>')?;
    let raw_name = after_fn[..gt_idx].trim().trim_matches(['"', '\'']);
    if raw_name.is_empty() {
        return None;
    }
    let body_start = &after_fn[gt_idx + 1..];
    let close_idx = body_start.find("</function>")?;
    let mut param_rest = &body_start[..close_idx];

    let mut params = BTreeMap::new();
    while let Some(p_start) = param_rest.find("<parameter=") {
        let after_p = &param_rest[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            return None;
        };
        let key = after_p[..p_gt].trim().trim_matches(['"', '\'']);
        if key.is_empty() {
            return None;
        }
        let val_start = &after_p[p_gt + 1..];
        let Some(p_end) = val_start.find("</parameter>") else {
            return None;
        };
        let val_raw = &val_start[..p_end];
        params.insert(key.to_owned(), parse_xml_param_value(val_raw));
        param_rest = &val_start[p_end + "</parameter>".len()..];
    }

    Some(BackendToolCall {
        id: default_id.to_owned(),
        name: raw_name.to_owned(),
        arguments_json: JsonValue::Object(params).to_json_string(),
    })
}

/// Extract structured [`BackendToolCall`] records from `<tool_call>` / `<|tool_call|>` blocks
/// honoring `declared_tools` and [`ToolChoicePolicy`].
///
/// Malformed JSON (`{...`) or malformed XML (`<function=...`) payloads are NEVER silently fabricated
/// into `"saebyeok_exec"` calls.
#[must_use]
pub fn parse_structured_tool_calls_with_policy(
    assistant_text: &str,
    declared_tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> (String, Vec<BackendToolCall>) {
    if matches!(tool_choice, ToolChoicePolicy::None) {
        return (assistant_text.to_owned(), Vec::new());
    }

    let mut visible = String::with_capacity(assistant_text.len());
    let mut calls = Vec::new();
    let mut rest = assistant_text;

    while let Some((open_idx, open_len)) = find_next_tool_call_open(rest) {
        visible.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + open_len..];
        let Some((close_idx, close_len)) = find_next_tool_call_close(after_open) else {
            visible.push_str(&rest[open_idx..]);
            rest = "";
            break;
        };
        let inner = after_open[..close_idx].trim();
        if !inner.is_empty() {
            let default_id = format!("call_{}", calls.len() + 1);
            let parsed = parse_json_tool_call(inner, &default_id)
                .or_else(|| parse_qwen_xml_tool_call(inner, &default_id));

            if let Some(call) = parsed {
                let allowed = match tool_choice {
                    ToolChoicePolicy::Named(required) => call.name == required.trim(),
                    ToolChoicePolicy::Auto | ToolChoicePolicy::Required => true,
                    ToolChoicePolicy::None => false,
                };
                if allowed {
                    calls.push(call);
                }
            } else if declared_tools.is_empty()
                && !matches!(tool_choice, ToolChoicePolicy::Named(_))
                && !inner.starts_with('{')
                && !inner.starts_with('[')
                && !inner.starts_with("<function=")
            {
                let mut arguments_json = String::with_capacity(inner.len() + 12);
                arguments_json.push_str("{\"cmd\":");
                json_escape_into(inner, &mut arguments_json);
                arguments_json.push('}');
                calls.push(BackendToolCall {
                    id: default_id,
                    name: "saebyeok_exec".to_owned(),
                    arguments_json,
                });
            }
        }
        rest = &after_open[close_idx + close_len..];
    }
    visible.push_str(rest);
    (visible.trim().to_owned(), calls)
}

/// Legacy 1-argument structured tool-call extractor preserving backward compatibility when
/// `declared_tools` is empty (`Auto` policy), while rejecting malformed JSON/XML fabrications.
#[must_use]
pub fn parse_structured_tool_calls(assistant_text: &str) -> (String, Vec<BackendToolCall>) {
    parse_structured_tool_calls_with_policy(assistant_text, &[], &ToolChoicePolicy::Auto)
}

fn format_tool_response_block(msg: &BackendChatMessage) -> String {
    match msg.tool_call_id.as_deref().map(str::trim) {
        Some(id) if !id.is_empty() => {
            format!(
                "<tool_response tool_call_id=\"{id}\">\n{}\n{TOOL_RESPONSE_CLOSE}",
                msg.content
            )
        }
        _ => format!("{TOOL_RESPONSE_OPEN}\n{}\n{TOOL_RESPONSE_CLOSE}", msg.content),
    }
}

/// Format a multi-turn [`BackendChatMessage`] conversation into `(system, user_turns_body)`.
#[must_use]
pub fn format_multiturn_chatml_messages(
    messages: &[BackendChatMessage],
) -> (Option<String>, String) {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut turns: Vec<&BackendChatMessage> = Vec::new();

    for msg in messages {
        if msg.role == BackendChatRole::System {
            if !msg.content.is_empty() {
                system_parts.push(msg.content.as_str());
            }
        } else {
            turns.push(msg);
        }
    }

    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    let mut body = String::new();
    let mut prev_role: Option<BackendChatRole> = None;

    for (idx, msg) in turns.iter().enumerate() {
        match msg.role {
            BackendChatRole::User => {
                if idx > 0 {
                    body.push_str(CHATML_IM_END);
                    body.push('\n');
                    body.push_str(CHATML_IM_START);
                    body.push_str("user\n");
                }
                body.push_str(&msg.content);
                prev_role = Some(BackendChatRole::User);
            }
            BackendChatRole::Assistant => {
                body.push_str(CHATML_IM_END);
                body.push('\n');
                body.push_str(CHATML_IM_START);
                body.push_str("assistant\n");
                body.push_str(&msg.content);
                prev_role = Some(BackendChatRole::Assistant);
            }
            BackendChatRole::Tool => {
                let block = format_tool_response_block(msg);
                if idx == 0 {
                    body.push_str(&block);
                } else if prev_role == Some(BackendChatRole::Tool) {
                    body.push('\n');
                    body.push_str(&block);
                } else {
                    body.push_str(CHATML_IM_END);
                    body.push('\n');
                    body.push_str(CHATML_IM_START);
                    body.push_str("user\n");
                    body.push_str(&block);
                }
                prev_role = Some(BackendChatRole::Tool);
            }
            BackendChatRole::System => {}
        }
    }

    (system, body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<BackendToolDef> {
        vec![BackendToolDef {
            name: "read_file".to_owned(),
            description: "Read file contents".to_owned(),
            parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#
                .to_owned(),
        }]
    }

    #[test]
    fn test_json_id_preservation_and_qwen_xml_tool_call_parsing() {
        let text = concat!(
            "Inspecting workspace.\n",
            "<tool_call>{\"id\":\"call_custom_7\",\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>\n",
            "<tool_call>\n",
            "<function=read_file>\n",
            "<parameter=path>docs/ARCHITECTURE.md</parameter>\n",
            "<parameter=limit>40</parameter>\n",
            "<parameter=strict>true</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );
        let tools = sample_tools();
        let (visible, calls) =
            parse_structured_tool_calls_with_policy(text, &tools, &ToolChoicePolicy::Auto);
        assert_eq!(visible, "Inspecting workspace.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_custom_7");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, r#"{"path":"Cargo.toml"}"#);
        assert_eq!(calls[1].id, "call_2");
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(
            calls[1].arguments_json,
            r#"{"limit":40,"path":"docs/ARCHITECTURE.md","strict":true}"#
        );
    }

    #[test]
    fn test_policy_blocks_broken_json_saebyeok_exec_fallback_and_invalid_arg_strings() {
        let raw = "Checking <tool_call>status --json</tool_call>";
        let tools = sample_tools();

        // Declared tools non-empty -> plain CLI command blocked
        let (_, calls_blocked) =
            parse_structured_tool_calls_with_policy(raw, &tools, &ToolChoicePolicy::Auto);
        assert!(calls_blocked.is_empty());

        // Legacy empty tools -> plain CLI command emits saebyeok_exec
        let (_, calls_legacy) = parse_structured_tool_calls(raw);
        assert_eq!(calls_legacy.len(), 1);
        assert_eq!(calls_legacy[0].name, "saebyeok_exec");

        // Malformed JSON `{...` or malformed `<function=` MUST NOT fabricate saebyeok_exec!
        let broken_json = "Oops <tool_call>{\"name\":\"read_file\", bad_json}</tool_call>";
        assert!(parse_structured_tool_calls(broken_json).1.is_empty());

        let broken_arg_str =
            "<tool_call>{\"name\":\"read_file\",\"arguments\":\"{not_valid_json\"}</tool_call>";
        assert!(parse_structured_tool_calls(broken_arg_str).1.is_empty());

        // ToolChoicePolicy::None suppresses all tool-call parsing verbatim
        let xml = "Hi <tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call>";
        let (vis_none, calls_none) =
            parse_structured_tool_calls_with_policy(xml, &tools, &ToolChoicePolicy::None);
        assert_eq!(vis_none, xml);
        assert!(calls_none.is_empty());
    }

    #[test]
    fn test_format_multiturn_chatml_messages_balanced_with_tool_response() {
        let mut tool_msg = BackendChatMessage::new(BackendChatRole::Tool, "version = \"0.3.6\"");
        tool_msg.tool_call_id = Some("call_42".to_owned());

        let msgs = vec![
            BackendChatMessage::new(BackendChatRole::System, "You are SAEBYEOK."),
            BackendChatMessage::new(BackendChatRole::User, "Read Cargo.toml"),
            BackendChatMessage::new(
                BackendChatRole::Assistant,
                "<tool_call>{\"id\":\"call_42\",\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>",
            ),
            tool_msg,
        ];

        let (sys, body) = format_multiturn_chatml_messages(&msgs);
        assert_eq!(sys.as_deref(), Some("You are SAEBYEOK."));
        let full = format!(
            "{CHATML_IM_START}system\n{}{CHATML_IM_END}\n{CHATML_IM_START}user\n{body}{CHATML_IM_END}\n{CHATML_IM_START}assistant\n<think>\n\n</think>\n\n",
            sys.as_deref().unwrap()
        );
        assert_eq!(full.matches(CHATML_IM_START).count(), 5);
        assert_eq!(full.matches(CHATML_IM_END).count(), 4);
    }
}
