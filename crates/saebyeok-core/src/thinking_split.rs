// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O streaming `<think>...</think>` splitter across arbitrary UTF-8 SSE chunk
//! boundaries while leaving `<tool_call>...</tool_call>` and `<|tool_call|>...</|tool_call|>`
//! payloads completely untouched (`#![forbid(unsafe_code)]`, `0` OS/FS/socket/FFI imports).

use crate::tokenizer::{
    THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN,
    TOOL_CALL_OPEN_XML,
};

/// Incremental reasoning/content output delta produced by [`ThinkingStreamSplitter`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ThinkingSplitDelta {
    pub reasoning: String,
    pub content: String,
}

impl ThinkingSplitDelta {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SplitState {
    #[default]
    Content,
    InsideThink,
    InsideToolCallXml,
    InsideToolCallPipe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentTagKind {
    ThinkOpen,
    ToolCallXmlOpen,
    ToolCallPipeOpen,
}

#[inline]
fn longest_suffix_matching_prefix(s: &str, tags: &[&str]) -> usize {
    let bytes = s.as_bytes();
    let max_tag_prefix = tags
        .iter()
        .map(|t| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let max_check = bytes.len().min(max_tag_prefix);
    for len in (1..=max_check).rev() {
        let start = bytes.len() - len;
        if !s.is_char_boundary(start) {
            continue;
        }
        let suffix = &bytes[start..];
        if tags.iter().any(|tag| tag.as_bytes().starts_with(suffix)) {
            return len;
        }
    }
    0
}

#[inline]
fn earliest_content_tag(haystack: &str) -> Option<(usize, ContentTagKind)> {
    let candidates = [
        (haystack.find(THINK_OPEN), ContentTagKind::ThinkOpen),
        (
            haystack.find(TOOL_CALL_OPEN_XML),
            ContentTagKind::ToolCallXmlOpen,
        ),
        (
            haystack.find(TOOL_CALL_OPEN),
            ContentTagKind::ToolCallPipeOpen,
        ),
    ];
    let mut best: Option<(usize, ContentTagKind)> = None;
    for (pos_opt, kind) in candidates {
        if let Some(pos) = pos_opt {
            best = Some(match best {
                Some((prev, prev_kind)) if prev <= pos => (prev, prev_kind),
                _ => (pos, kind),
            });
        }
    }
    best
}

/// Streaming `<think>...</think>` parser tolerant of arbitrary UTF-8 chunk boundaries that
/// preserves `<tool_call>...</tool_call>` and `<|tool_call|>...</|tool_call|>` blocks verbatim
/// inside `content`.
#[derive(Debug, Clone, Default)]
pub struct ThinkingStreamSplitter {
    state: SplitState,
    pending: String,
}

impl ThinkingStreamSplitter {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SplitState::Content,
            pending: String::new(),
        }
    }

    #[must_use]
    pub const fn new_in_thinking() -> Self {
        Self {
            state: SplitState::InsideThink,
            pending: String::new(),
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.state = SplitState::Content;
        self.pending.clear();
    }

    #[inline]
    #[must_use]
    pub const fn is_inside_thinking(&self) -> bool {
        matches!(self.state, SplitState::InsideThink)
    }

    #[inline]
    #[must_use]
    pub const fn is_inside_tool_call(&self) -> bool {
        matches!(
            self.state,
            SplitState::InsideToolCallXml | SplitState::InsideToolCallPipe
        )
    }

    /// Feed an incremental UTF-8 SSE delta and return the newly resolved `(reasoning, content)`.
    pub fn push_chunk(&mut self, delta: &str) -> ThinkingSplitDelta {
        let mut out = ThinkingSplitDelta::default();
        if delta.is_empty() {
            return out;
        }
        self.pending.push_str(delta);

        loop {
            match self.state {
                SplitState::Content => {
                    if let Some((idx, kind)) = earliest_content_tag(&self.pending) {
                        if idx > 0 {
                            out.content.push_str(&self.pending[..idx]);
                        }
                        match kind {
                            ContentTagKind::ThinkOpen => {
                                self.pending.drain(..idx + THINK_OPEN.len());
                                self.state = SplitState::InsideThink;
                            }
                            ContentTagKind::ToolCallXmlOpen => {
                                out.content.push_str(TOOL_CALL_OPEN_XML);
                                self.pending.drain(..idx + TOOL_CALL_OPEN_XML.len());
                                self.state = SplitState::InsideToolCallXml;
                            }
                            ContentTagKind::ToolCallPipeOpen => {
                                out.content.push_str(TOOL_CALL_OPEN);
                                self.pending.drain(..idx + TOOL_CALL_OPEN.len());
                                self.state = SplitState::InsideToolCallPipe;
                            }
                        }
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(
                        &self.pending,
                        &[THINK_OPEN, TOOL_CALL_OPEN_XML, TOOL_CALL_OPEN],
                    );
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                SplitState::InsideThink => {
                    if let Some(idx) = self.pending.find(THINK_CLOSE) {
                        if idx > 0 {
                            out.reasoning.push_str(&self.pending[..idx]);
                        }
                        self.pending.drain(..idx + THINK_CLOSE.len());
                        self.state = SplitState::Content;
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(&self.pending, &[THINK_CLOSE]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.reasoning.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                SplitState::InsideToolCallXml => {
                    if let Some(idx) = self.pending.find(TOOL_CALL_CLOSE) {
                        let end = idx + TOOL_CALL_CLOSE.len();
                        out.content.push_str(&self.pending[..end]);
                        self.pending.drain(..end);
                        self.state = SplitState::Content;
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(&self.pending, &[TOOL_CALL_CLOSE]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                SplitState::InsideToolCallPipe => {
                    if let Some(idx) = self.pending.find(TOOL_CALL_CLOSE_ALT) {
                        let end = idx + TOOL_CALL_CLOSE_ALT.len();
                        out.content.push_str(&self.pending[..end]);
                        self.pending.drain(..end);
                        self.state = SplitState::Content;
                        continue;
                    }
                    let hold =
                        longest_suffix_matching_prefix(&self.pending, &[TOOL_CALL_CLOSE_ALT]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
            }
        }
        out
    }

    /// Flush any buffered trailing bytes at end-of-stream into the active channel.
    pub fn finish(&mut self) -> ThinkingSplitDelta {
        let mut out = ThinkingSplitDelta::default();
        if self.pending.is_empty() {
            return out;
        }
        match self.state {
            SplitState::InsideThink => out.reasoning.push_str(&self.pending),
            SplitState::Content
            | SplitState::InsideToolCallXml
            | SplitState::InsideToolCallPipe => out.content.push_str(&self.pending),
        }
        self.pending.clear();
        out
    }
}

/// Batch-separate `<think>...</think>` into `(reasoning_content, content)` without altering
/// `<tool_call>...</tool_call>` blocks.
#[must_use]
pub fn split_thinking_and_content(text: &str) -> (String, String) {
    let mut splitter = ThinkingStreamSplitter::new();
    let mut first = splitter.push_chunk(text);
    let tail = splitter.finish();
    first.reasoning.push_str(&tail.reasoning);
    first.content.push_str(&tail.content);
    (first.reasoning, first.content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_thinking_splitter_char_by_char_and_tool_call_preservation() {
        let full = "<think>단계별 추론</think>답변입니다.<tool_call>{\"name\":\"t\",\"arguments\":{\"note\":\"<think>ignored</think>\"}}</tool_call>";
        let mut sp = ThinkingStreamSplitter::new();
        let mut r = String::new();
        let mut c = String::new();
        for ch in full.chars() {
            let mut b = [0u8; 4];
            let d = sp.push_chunk(ch.encode_utf8(&mut b));
            r.push_str(&d.reasoning);
            c.push_str(&d.content);
        }
        let tail = sp.finish();
        r.push_str(&tail.reasoning);
        c.push_str(&tail.content);

        assert_eq!(r, "단계별 추론");
        assert_eq!(
            c,
            "답변입니다.<tool_call>{\"name\":\"t\",\"arguments\":{\"note\":\"<think>ignored</think>\"}}</tool_call>"
        );
    }
}
