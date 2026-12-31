// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust GPT-2 / Qwen3.6 Byte-Level BPE tokenizer (`tokenizer.json`) with symbol-ID interned
//! merging (`248,320+` vocab), exact Qwen3.6 pre-tokenization, ChatML `<think>` formatting, and
//! dual `<tool_call>` / `<|tool_call|>` helpers (`0` unsafe, `0` OS I/O, `0` external crates).

use core::cmp::Reverse;
use core::fmt;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::backend_port::BackendToolCall;
use crate::json_mini::{parse_json, JsonError, JsonValue};

/// Canonical ChatML turn start marker.
pub const CHATML_IM_START: &str = "<|im_start|>";
/// Canonical ChatML turn end marker.
pub const CHATML_IM_END: &str = "<|im_end|>";
/// Canonical end-of-text marker.
pub const CHATML_ENDOFTEXT: &str = "<|endoftext|>";
/// Canonical Qwen3.6 thinking opening tag.
pub const THINK_OPEN: &str = "<think>";
/// Canonical Qwen3.6 thinking closing tag.
pub const THINK_CLOSE: &str = "</think>";
/// Canonical legacy/pipe tool-call opening tag.
pub const TOOL_CALL_OPEN: &str = "<|tool_call|>";
/// Canonical Qwen3.6 XML tool-call opening tag.
pub const TOOL_CALL_OPEN_XML: &str = "<tool_call>";
/// Canonical tool-call closing tag.
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// Alternative pipe-delimited tool-call closing tag.
pub const TOOL_CALL_CLOSE_ALT: &str = "</|tool_call|>";

/// Reversible GPT-2 / Qwen 256-byte to Unicode lookup table (`[char; 256]`).
#[must_use]
pub fn build_byte_to_unicode() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in 33usize..=126 {
        is_direct[b] = true;
    }
    for b in 161usize..=172 {
        is_direct[b] = true;
    }
    for b in 174usize..=255 {
        is_direct[b] = true;
    }

    let mut table = ['\0'; 256];
    let mut extra: u32 = 256;
    for b in 0usize..256 {
        if is_direct[b] {
            table[b] = char::from(b as u8);
        } else {
            table[b] = char::from_u32(extra).expect("GPT-2 byte_to_unicode scalar is valid");
            extra += 1;
        }
    }
    table
}

/// Reversible Unicode codepoint (`< 512`) to raw byte table inverse of [`build_byte_to_unicode`].
#[must_use]
pub fn build_unicode_to_byte(byte_to_unicode: &[char; 256]) -> [Option<u8>; 512] {
    let mut inv = [None; 512];
    for (b, &ch) in byte_to_unicode.iter().enumerate() {
        let code = ch as usize;
        if code < inv.len() {
            inv[code] = Some(b as u8);
        }
    }
    inv
}

/// Errors produced by [`TokenizerCodec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    Json(JsonError),
    MissingField(&'static str),
    InvalidFormat(&'static str),
    UnknownTokenId(u32),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(err) => write!(f, "tokenizer.json parse failure: {err}"),
            Self::MissingField(field) => {
                write!(f, "tokenizer.json missing required field '{field}'")
            }
            Self::InvalidFormat(msg) => write!(f, "invalid tokenizer.json format: {msg}"),
            Self::UnknownTokenId(id) => write!(f, "unknown token id {id}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<JsonError> for TokenizerError {
    fn from(value: JsonError) -> Self {
        Self::Json(value)
    }
}

#[inline]
fn pack_symbol_pair(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

fn intern_symbol(
    symbol_to_id: &mut HashMap<String, u32>,
    id_to_symbol: &mut Vec<String>,
    symbol_to_vocab_id: &mut Vec<Option<u32>>,
    sym: &str,
) -> Result<u32, TokenizerError> {
    if let Some(&existing) = symbol_to_id.get(sym) {
        return Ok(existing);
    }
    let id = u32::try_from(id_to_symbol.len())
        .map_err(|_| TokenizerError::InvalidFormat("interned symbol table overflows u32"))?;
    let owned = sym.to_owned();
    id_to_symbol.push(owned.clone());
    symbol_to_vocab_id.push(None);
    symbol_to_id.insert(owned, id);
    Ok(id)
}

/// Pure-Rust Byte-Level BPE codec parsed from HuggingFace `tokenizer.json` with `u32` symbol
/// interning for fast `248,320+` vocabulary loading and zero-String-allocation BPE merging.
#[derive(Debug, Clone)]
pub struct TokenizerCodec {
    unicode_to_byte: [Option<u8>; 512],
    byte_sym_ids: [u32; 256],
    symbol_to_id: HashMap<String, u32>,
    id_to_symbol: Vec<String>,
    symbol_to_vocab_id: Vec<Option<u32>>,
    token_to_id: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    /// Key: `((left_sym_id as u64) << 32) | (right_sym_id as u64)` -> `(rank, merged_sym_id)`.
    merge_ranks: HashMap<u64, (u32, u32)>,
    /// Added tokens sorted longest-first for greedy literal splitting.
    added_tokens: Vec<(String, u32)>,
    added_first_byte: [bool; 256],
    added_two_byte_buckets: HashMap<u16, Vec<usize>>,
    added_single_byte: Vec<usize>,
    added_token_ids: HashSet<u32>,
    special_ids: HashSet<u32>,
}

impl TokenizerCodec {
    /// Parse a HuggingFace `tokenizer.json` payload (supports both `"a b"` string merges
    /// and `["a", "b"]` pair-array merges).
    pub fn from_tokenizer_json(json_str: &str) -> Result<Self, TokenizerError> {
        let root = parse_json(json_str)?;
        let model = root
            .get("model")
            .ok_or(TokenizerError::MissingField("model"))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(JsonValue::as_object)
            .ok_or(TokenizerError::MissingField("model.vocab"))?;

        let byte_to_unicode = build_byte_to_unicode();
        let unicode_to_byte = build_unicode_to_byte(&byte_to_unicode);

        let initial_cap = vocab_obj.len().saturating_add(256);
        let mut symbol_to_id: HashMap<String, u32> = HashMap::with_capacity(initial_cap);
        let mut id_to_symbol: Vec<String> = Vec::with_capacity(initial_cap);
        let mut symbol_to_vocab_id: Vec<Option<u32>> = Vec::with_capacity(initial_cap);

        let mut byte_sym_ids = [0u32; 256];
        let mut utf8_buf = [0u8; 4];
        for b in 0usize..256 {
            let s = byte_to_unicode[b].encode_utf8(&mut utf8_buf);
            byte_sym_ids[b] =
                intern_symbol(&mut symbol_to_id, &mut id_to_symbol, &mut symbol_to_vocab_id, s)?;
        }

        let mut token_to_id = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_token = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            let id_u64 = id_val.as_u64().ok_or(TokenizerError::InvalidFormat(
                "model.vocab values must be non-negative integers",
            ))?;
            let id = u32::try_from(id_u64)
                .map_err(|_| TokenizerError::InvalidFormat("token id overflows u32"))?;
            let sym_id = intern_symbol(
                &mut symbol_to_id,
                &mut id_to_symbol,
                &mut symbol_to_vocab_id,
                tok,
            )?;
            symbol_to_vocab_id[sym_id as usize] = Some(id);
            token_to_id.insert(tok.clone(), id);
            id_to_token.insert(id, tok.clone());
        }

        let mut merge_ranks: HashMap<u64, (u32, u32)> = HashMap::new();
        if let Some(merges_val) = model.get("merges") {
            let merges_arr = merges_val
                .as_array()
                .ok_or(TokenizerError::InvalidFormat("model.merges must be an array"))?;
            merge_ranks.reserve(merges_arr.len());
            let mut combined_scratch = String::with_capacity(64);
            for (rank_usize, entry) in merges_arr.iter().enumerate() {
                let rank = u32::try_from(rank_usize)
                    .map_err(|_| TokenizerError::InvalidFormat("merge rank overflows u32"))?;
                let (left_str, right_str): (&str, &str) = match entry {
                    JsonValue::String(s) => s.split_once(' ').ok_or(
                        TokenizerError::InvalidFormat(
                            "string merge entry must contain a space separator",
                        ),
                    )?,
                    JsonValue::Array(pair) => {
                        if pair.len() != 2 {
                            return Err(TokenizerError::InvalidFormat(
                                "array merge entry must have exactly 2 elements",
                            ));
                        }
                        let a = pair[0].as_str().ok_or(TokenizerError::InvalidFormat(
                            "merge pair[0] must be string",
                        ))?;
                        let b = pair[1].as_str().ok_or(TokenizerError::InvalidFormat(
                            "merge pair[1] must be string",
                        ))?;
                        (a, b)
                    }
                    _ => {
                        return Err(TokenizerError::InvalidFormat(
                            "merge entry must be string or 2-string array",
                        ))
                    }
                };
                if left_str.is_empty() || right_str.is_empty() {
                    return Err(TokenizerError::InvalidFormat(
                        "merge tokens must be non-empty",
                    ));
                }
                let left_id = intern_symbol(
                    &mut symbol_to_id,
                    &mut id_to_symbol,
                    &mut symbol_to_vocab_id,
                    left_str,
                )?;
                let right_id = intern_symbol(
                    &mut symbol_to_id,
                    &mut id_to_symbol,
                    &mut symbol_to_vocab_id,
                    right_str,
                )?;
                let key = pack_symbol_pair(left_id, right_id);
                if !merge_ranks.contains_key(&key) {
                    combined_scratch.clear();
                    combined_scratch.push_str(left_str);
                    combined_scratch.push_str(right_str);
                    let merged_id = intern_symbol(
                        &mut symbol_to_id,
                        &mut id_to_symbol,
                        &mut symbol_to_vocab_id,
                        &combined_scratch,
                    )?;
                    merge_ranks.insert(key, (rank, merged_id));
                }
            }
        }

        let mut added_tokens = Vec::new();
        let mut added_first_byte = [false; 256];
        let mut added_token_ids = HashSet::new();
        let mut special_ids = HashSet::new();
        if let Some(added_val) = root.get("added_tokens") {
            let arr = added_val
                .as_array()
                .ok_or(TokenizerError::InvalidFormat("added_tokens must be an array"))?;
            for item in arr {
                let content = item
                    .get("content")
                    .and_then(JsonValue::as_str)
                    .ok_or(TokenizerError::InvalidFormat("added_token missing content"))?;
                if content.is_empty() {
                    continue;
                }
                let id_u64 = item
                    .get("id")
                    .and_then(JsonValue::as_u64)
                    .ok_or(TokenizerError::InvalidFormat("added_token missing integer id"))?;
                let id = u32::try_from(id_u64)
                    .map_err(|_| TokenizerError::InvalidFormat("added_token id overflows u32"))?;
                let is_special = matches!(item.get("special"), Some(JsonValue::Bool(true)));
                token_to_id.insert(content.to_owned(), id);
                id_to_token.insert(id, content.to_owned());
                if let Some(&first_b) = content.as_bytes().first() {
                    added_first_byte[usize::from(first_b)] = true;
                }
                added_tokens.push((content.to_owned(), id));
                added_token_ids.insert(id);
                if is_special {
                    special_ids.insert(id);
                }
            }
        }

        // Longest literal first for greedy deterministic matching; tie-break by id ascending.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut added_two_byte_buckets: HashMap<u16, Vec<usize>> = HashMap::new();
        let mut added_single_byte: Vec<usize> = Vec::new();
        for (idx, (content, _)) in added_tokens.iter().enumerate() {
            let b = content.as_bytes();
            if b.len() >= 2 {
                let key = u16::from_le_bytes([b[0], b[1]]);
                added_two_byte_buckets.entry(key).or_default().push(idx);
            } else if b.len() == 1 {
                added_single_byte.push(idx);
            }
        }

        Ok(Self {
            unicode_to_byte,
            byte_sym_ids,
            symbol_to_id,
            id_to_symbol,
            symbol_to_vocab_id,
            token_to_id,
            id_to_token,
            merge_ranks,
            added_tokens,
            added_first_byte,
            added_two_byte_buckets,
            added_single_byte,
            added_token_ids,
            special_ids,
        })
    }

    /// Total number of registered token IDs (base vocab + added tokens).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Total number of interned BPE symbols.
    #[must_use]
    pub fn interned_symbol_count(&self) -> usize {
        self.symbol_to_id.len()
    }

    /// Look up a token ID by exact string representation.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Look up a token string by ID.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    /// Returns `true` if `id` is marked `special: true` in `added_tokens`.
    #[must_use]
    pub fn is_special_id(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Returns the ID for `<|im_end|>` if present in the vocabulary.
    #[must_use]
    pub fn im_end_id(&self) -> Option<u32> {
        self.token_to_id(CHATML_IM_END)
    }

    /// Returns the ID for `<|endoftext|>` if present in the vocabulary.
    #[must_use]
    pub fn endoftext_id(&self) -> Option<u32> {
        self.token_to_id(CHATML_ENDOFTEXT)
    }

    /// Encode arbitrary UTF-8 text (including Korean and ChatML special tags) into token IDs.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut sym_scratch: Vec<u32> = Vec::with_capacity(64);
        let bytes = text.as_bytes();
        let len = text.len();
        let mut plain_start = 0usize;
        let mut pos = 0usize;

        while pos < len {
            let mut matched: Option<(usize, u32)> = None;
            if self.added_first_byte[usize::from(bytes[pos])] {
                let tail = &text[pos..];
                if pos + 1 < len {
                    let key2 = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                    if let Some(bucket) = self.added_two_byte_buckets.get(&key2) {
                        for &idx in bucket {
                            let (ref tok, id) = self.added_tokens[idx];
                            if tail.starts_with(tok.as_str()) {
                                matched = Some((tok.len(), id));
                                break;
                            }
                        }
                    }
                }
                if matched.is_none() {
                    for &idx in &self.added_single_byte {
                        let (ref tok, id) = self.added_tokens[idx];
                        if tail.starts_with(tok.as_str()) {
                            matched = Some((tok.len(), id));
                            break;
                        }
                    }
                }
            }
            if let Some((tok_len, tok_id)) = matched {
                if pos > plain_start {
                    self.encode_plain_segment(&text[plain_start..pos], &mut sym_scratch, &mut out);
                }
                out.push(tok_id);
                pos += tok_len;
                plain_start = pos;
            } else {
                let ch_len = text[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
                pos += ch_len;
            }
        }

        if plain_start < len {
            self.encode_plain_segment(&text[plain_start..len], &mut sym_scratch, &mut out);
        }
        out
    }

    fn encode_plain_segment(&self, segment: &str, sym_scratch: &mut Vec<u32>, out: &mut Vec<u32>) {
        for piece in pretokenize_qwen36_utf8(segment) {
            self.encode_bpe_piece(piece, sym_scratch, out);
        }
    }

    fn encode_bpe_piece(&self, piece: &str, symbols: &mut Vec<u32>, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return;
        }
        symbols.clear();
        symbols.reserve(bytes.len());
        for &b in bytes {
            symbols.push(self.byte_sym_ids[usize::from(b)]);
        }

        if symbols.len() >= 32 {
            self.merge_bpe_symbols_priority_queue(symbols);
        } else {
            self.merge_bpe_symbols_small(symbols);
        }

        for &sym_id in symbols.iter() {
            if let Some(vocab_id) = self.symbol_to_vocab_id[sym_id as usize] {
                out.push(vocab_id);
            } else {
                // Fallback to individual byte-level symbols so no valid UTF-8 input fails.
                let sym_str = &self.id_to_symbol[sym_id as usize];
                for ch in sym_str.chars() {
                    let code = ch as usize;
                    if code < self.unicode_to_byte.len() {
                        if let Some(raw_b) = self.unicode_to_byte[code] {
                            let b_sym = self.byte_sym_ids[usize::from(raw_b)];
                            if let Some(vid) = self.symbol_to_vocab_id[b_sym as usize] {
                                out.push(vid);
                                continue;
                            }
                        }
                    }
                    let mut single = [0u8; 4];
                    let s = ch.encode_utf8(&mut single);
                    if let Some(&id) = self.token_to_id.get(s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Decode token IDs back into UTF-8 text. When `skip_special` is `true`, tokens marked
    /// `special: true` in `added_tokens` are omitted; when `false`, they are emitted verbatim.
    pub fn decode_with_specials(
        &self,
        ids: &[u32],
        skip_special: bool,
    ) -> Result<String, TokenizerError> {
        let mut out = String::new();
        let mut pending_bytes: Vec<u8> = Vec::new();

        for &id in ids {
            let tok = self
                .id_to_token
                .get(&id)
                .ok_or(TokenizerError::UnknownTokenId(id))?;
            if self.special_ids.contains(&id) {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                if !skip_special {
                    out.push_str(tok);
                }
                continue;
            }
            if self.added_token_ids.contains(&id) {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                out.push_str(tok);
                continue;
            }

            for ch in tok.chars() {
                let code = ch as usize;
                if code < self.unicode_to_byte.len() {
                    if let Some(b) = self.unicode_to_byte[code] {
                        pending_bytes.push(b);
                        continue;
                    }
                }
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                out.push(ch);
            }
        }

        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        Ok(out)
    }

    fn merge_bpe_symbols_small(&self, symbols: &mut Vec<u32>) {
        while symbols.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair: Option<(u32, u32, u32)> = None;
            for i in 0..(symbols.len() - 1) {
                let a = symbols[i];
                let b = symbols[i + 1];
                if let Some(&(rank, merged_id)) = self.merge_ranks.get(&pack_symbol_pair(a, b)) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((a, b, merged_id));
                    }
                }
            }
            let Some((best_a, best_b, best_merged)) = best_pair else {
                break;
            };

            let mut w = 0usize;
            let mut i = 0usize;
            let n = symbols.len();
            while i < n {
                if i + 1 < n && symbols[i] == best_a && symbols[i + 1] == best_b {
                    symbols[w] = best_merged;
                    w += 1;
                    i += 2;
                } else {
                    symbols[w] = symbols[i];
                    w += 1;
                    i += 1;
                }
            }
            symbols.truncate(w);
        }
    }

    /// `O(L log L)` min-heap + doubly-linked list BPE merger for long pieces (`L >= 32`),
    /// producing 100% identical token sequences to [`Self::merge_bpe_symbols_small`].
    fn merge_bpe_symbols_priority_queue(&self, symbols: &mut Vec<u32>) {
        let n = symbols.len();
        if n < 2 {
            return;
        }
        let mut prev = vec![u32::MAX; n];
        let mut next = vec![u32::MAX; n];
        let mut alive = vec![true; n];
        for i in 0..n {
            if i > 0 {
                prev[i] = (i - 1) as u32;
            }
            if i + 1 < n {
                next[i] = (i + 1) as u32;
            }
        }

        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&(rank, _)) = self
                .merge_ranks
                .get(&pack_symbol_pair(symbols[i], symbols[i + 1]))
            {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((expected_rank, left))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let r_u32 = next[left];
            if r_u32 == u32::MAX {
                continue;
            }
            let right = r_u32 as usize;
            if !alive[right] {
                continue;
            }
            let Some(&(cur_rank, merged_sym)) = self
                .merge_ranks
                .get(&pack_symbol_pair(symbols[left], symbols[right]))
            else {
                continue;
            };
            if cur_rank != expected_rank {
                continue;
            }

            symbols[left] = merged_sym;
            alive[right] = false;
            let after_right = next[right];
            next[left] = after_right;
            if after_right != u32::MAX {
                prev[after_right as usize] = left as u32;
            }

            let p_u32 = prev[left];
            if p_u32 != u32::MAX {
                let p = p_u32 as usize;
                if let Some(&(r_prev, _)) = self
                    .merge_ranks
                    .get(&pack_symbol_pair(symbols[p], symbols[left]))
                {
                    heap.push(Reverse((r_prev, p)));
                }
            }
            if after_right != u32::MAX {
                let ar = after_right as usize;
                if let Some(&(r_next, _)) = self
                    .merge_ranks
                    .get(&pack_symbol_pair(symbols[left], symbols[ar]))
                {
                    heap.push(Reverse((r_next, left)));
                }
            }
        }

        let mut w = 0usize;
        let mut cur = 0u32;
        while cur != u32::MAX {
            let idx = cur as usize;
            symbols[w] = symbols[idx];
            w += 1;
            cur = next[idx];
        }
        symbols.truncate(w);
    }

    /// Decode token IDs into human-readable UTF-8 text (delegates to
    /// [`Self::decode_with_specials`] with `skip_special = true`).
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode_with_specials(ids, true)
    }

    /// Returns `true` if `id` is present in the tokenizer's vocabulary or added tokens.
    #[inline]
    #[must_use]
    pub fn contains_id(&self, id: u32) -> bool {
        self.id_to_token.contains_key(&id)
    }

    /// Decode token IDs into the maximal valid UTF-8 prefix suitable for incremental streaming,
    /// withholding only incomplete trailing multi-byte UTF-8 sequences (`1..3` bytes).
    pub fn decode_streaming_prefix(
        &self,
        ids: &[u32],
        skip_special: bool,
    ) -> Result<String, TokenizerError> {
        let mut dec = IncrementalTokenDecoder::new(skip_special);
        let mut out = String::new();
        for &id in ids {
            dec.push_token_into(self, id, &mut out)?;
        }
        Ok(out)
    }
}

/// Push all valid UTF-8 segments and truly invalid mid-stream bytes (`U+FFFD`) from `pending`
/// into `out`, retaining only `0..3` incomplete trailing UTF-8 bytes in `pending`.
fn drain_utf8_streaming_prefix(pending: &mut Vec<u8>, out: &mut String) {
    let mut consumed = 0usize;
    while consumed < pending.len() {
        let rem = &pending[consumed..];
        match core::str::from_utf8(rem) {
            Ok(valid) => {
                out.push_str(valid);
                consumed = pending.len();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    if let Ok(prefix) = core::str::from_utf8(&rem[..valid_len]) {
                        out.push_str(prefix);
                    }
                    consumed += valid_len;
                }
                match err.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        consumed += bad_len;
                    }
                    None => break,
                }
            }
        }
    }
    if consumed > 0 {
        pending.drain(..consumed);
    }
}

/// Stateful `O(1)`-per-token incremental UTF-8 streaming decoder eliminating `O(N^2)` full-prefix re-decoding.
#[derive(Debug, Clone, Default)]
pub struct IncrementalTokenDecoder {
    pending_bytes: Vec<u8>,
    skip_special: bool,
}

impl IncrementalTokenDecoder {
    #[must_use]
    pub const fn new(skip_special: bool) -> Self {
        Self {
            pending_bytes: Vec::new(),
            skip_special,
        }
    }

    pub fn push_token_into(
        &mut self,
        codec: &TokenizerCodec,
        id: u32,
        out: &mut String,
    ) -> Result<(), TokenizerError> {
        let tok = codec
            .id_to_token
            .get(&id)
            .ok_or(TokenizerError::UnknownTokenId(id))?;
        if codec.special_ids.contains(&id) {
            if !self.pending_bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
                self.pending_bytes.clear();
            }
            if !self.skip_special {
                out.push_str(tok);
            }
            return Ok(());
        }
        if codec.added_token_ids.contains(&id) {
            if !self.pending_bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
                self.pending_bytes.clear();
            }
            out.push_str(tok);
            return Ok(());
        }

        for ch in tok.chars() {
            let code = ch as usize;
            if code < codec.unicode_to_byte.len() {
                if let Some(b) = codec.unicode_to_byte[code] {
                    self.pending_bytes.push(b);
                    continue;
                }
            }
            if !self.pending_bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
                self.pending_bytes.clear();
            }
            out.push(ch);
        }
        if !self.pending_bytes.is_empty() {
            drain_utf8_streaming_prefix(&mut self.pending_bytes, out);
        }
        Ok(())
    }

    pub fn flush_remaining_into(&mut self, out: &mut String) {
        if !self.pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
    }
}

/// Panic-free UTF-8 char-boundary substring slice helper for streaming delta emission.
#[must_use]
pub fn safe_utf8_slice(s: &str, start: usize, end: usize) -> &str {
    let mut lo = start.min(s.len());
    while lo < s.len() && !s.is_char_boundary(lo) {
        lo += 1;
    }
    let mut hi = end.min(s.len());
    while hi > lo && !s.is_char_boundary(hi) {
        hi -= 1;
    }
    if hi <= lo {
        ""
    } else {
        &s[lo..hi]
    }
}

/// Unicode Combining Mark (`\p{M}`) predicate covering standard diacritics, Indic/Arabic/Hebrew/
/// Thai/CJK combining marks, and variation selectors without external regex/Unicode crates.
#[inline]
fn is_unicode_mark(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x0300 {
        return false;
    }
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E4
            | 0x06E7..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x302A..=0x302F
            | 0x3099..=0x309A
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_qwen_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_qwen_number(c: char) -> bool {
    c.is_numeric() && !c.is_alphabetic()
}

#[inline]
fn is_qwen_letter_or_mark(c: char) -> bool {
    is_qwen_letter(c) || is_unicode_mark(c)
}

#[inline]
fn is_qwen_punct_or_symbol(c: char) -> bool {
    !c.is_whitespace() && !is_qwen_letter(c) && !is_unicode_mark(c) && !is_qwen_number(c)
}

#[inline]
fn match_ascii_contraction(tail: &[u8]) -> Option<usize> {
    if tail.len() < 2 || tail[0] != b'\'' {
        return None;
    }
    let b1 = tail[1].to_ascii_lowercase();
    if tail.len() >= 3 {
        let b2 = tail[2].to_ascii_lowercase();
        if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

/// Exact regex-free Qwen3.6 UTF-8 pre-tokenizer matching:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_qwen36_utf8(input: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = input.as_bytes();
    let len = input.len();
    let mut i = 0usize;

    while i < len {
        // Branch 1: `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
        if let Some(m_len) = match_ascii_contraction(&bytes[i..]) {
            pieces.push(&input[i..i + m_len]);
            i += m_len;
            continue;
        }

        let start = i;
        let ch = input[i..].chars().next().expect("i < len");
        let ch_len = ch.len_utf8();

        // Branch 2: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
        if is_qwen_letter_or_mark(ch) {
            i += ch_len;
            while i < len {
                let c = input[i..].chars().next().expect("i < len");
                if is_qwen_letter_or_mark(c) {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&input[start..i]);
            continue;
        }
        if ch != '\r' && ch != '\n' && !is_qwen_letter(ch) && !is_qwen_number(ch) {
            let next_pos = i + ch_len;
            if next_pos < len {
                let next_ch = input[next_pos..].chars().next().expect("next_pos < len");
                if is_qwen_letter_or_mark(next_ch) {
                    i = next_pos + next_ch.len_utf8();
                    while i < len {
                        let c = input[i..].chars().next().expect("i < len");
                        if is_qwen_letter_or_mark(c) {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&input[start..i]);
                    continue;
                }
            }
        }

        // Branch 3: `\p{N}` (single numeric character)
        if is_qwen_number(ch) {
            i += ch_len;
            pieces.push(&input[start..i]);
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
        if ch == ' ' {
            let next_pos = i + 1;
            if next_pos < len {
                let next_ch = input[next_pos..].chars().next().expect("next_pos < len");
                if is_qwen_punct_or_symbol(next_ch) {
                    i = next_pos + next_ch.len_utf8();
                    while i < len {
                        let c = input[i..].chars().next().expect("i < len");
                        if is_qwen_punct_or_symbol(c) {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                        i += 1;
                    }
                    pieces.push(&input[start..i]);
                    continue;
                }
            }
        } else if is_qwen_punct_or_symbol(ch) {
            i += ch_len;
            while i < len {
                let c = input[i..].chars().next().expect("i < len");
                if is_qwen_punct_or_symbol(c) {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            pieces.push(&input[start..i]);
            continue;
        }

        // Branches 5, 6, 7: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
        if ch.is_whitespace() {
            let mut scan = i;
            let mut last_crlf_end = i;
            let mut last_ws_start = i;
            let mut ws_count = 0usize;
            while scan < len {
                let c = input[scan..].chars().next().expect("scan < len");
                if !c.is_whitespace() {
                    break;
                }
                last_ws_start = scan;
                scan += c.len_utf8();
                ws_count += 1;
                if c == '\r' || c == '\n' {
                    last_crlf_end = scan;
                }
            }

            if last_crlf_end > start {
                // Branch 5: `\s*[\r\n]+`
                i = last_crlf_end;
            } else if scan < len && ws_count >= 2 {
                // Branch 6: `\s+(?!\S)` leaves the final whitespace char for the following token
                i = last_ws_start;
            } else {
                // Branch 6 (at EOF) or Branch 7: `\s+`
                i = scan;
            }
            pieces.push(&input[start..i]);
            continue;
        }

        // Fallback safety guard (unreachable for valid UTF-8)
        i += ch_len;
        pieces.push(&input[start..i]);
    }

    pieces
}

/// Format an optional system message and user prompt into canonical Qwen3.6 ChatML turns with
/// configurable `<think>` reasoning mode:
/// - `enable_thinking == false` -> `<|im_start|>assistant\n<think>\n\n</think>\n\n` (fast default)
/// - `enable_thinking == true`  -> `<|im_start|>assistant\n<think>\n`
#[must_use]
pub fn format_chatml_prompt_with_thinking(
    system: Option<&str>,
    user: &str,
    enable_thinking: bool,
) -> String {
    let assistant_prefix = if enable_thinking {
        format!("{CHATML_IM_START}assistant\n{THINK_OPEN}\n")
    } else {
        format!("{CHATML_IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n")
    };
    match system {
        Some(sys) => format!(
            "{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n{CHATML_IM_START}user\n{user}{CHATML_IM_END}\n{assistant_prefix}"
        ),
        None => format!(
            "{CHATML_IM_START}user\n{user}{CHATML_IM_END}\n{assistant_prefix}"
        ),
    }
}

/// Format an optional system message and user prompt into canonical Qwen3.6 fast non-thinking
/// ChatML turns (`<|im_start|>assistant\n<think>\n\n</think>\n\n`).
#[must_use]
pub fn format_chatml_prompt(system: Option<&str>, user: &str) -> String {
    format_chatml_prompt_with_thinking(system, user, false)
}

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

/// Extract trimmed tool-call payloads enclosed between either `<tool_call>` or `<|tool_call|>`
/// and `</tool_call>` (or `</|tool_call|>`).
#[must_use]
pub fn extract_tool_calls(assistant_text: &str) -> Vec<&str> {
    let mut calls = Vec::new();
    let mut rest = assistant_text;
    while let Some((open_idx, open_len)) = find_next_tool_call_open(rest) {
        let after_open = &rest[open_idx + open_len..];
        let Some((close_idx, close_len)) = find_next_tool_call_close(after_open) else {
            break;
        };
        calls.push(after_open[..close_idx].trim());
        rest = &after_open[close_idx + close_len..];
    }
    calls
}

/// Returns `true` if `assistant_text` contains any unclosed or nested `<tool_call>` or
/// `<|tool_call|>` opening tag (used for fail-closed tool-call gating).
#[must_use]
pub fn has_unclosed_tool_call(assistant_text: &str) -> bool {
    let mut rest = assistant_text;
    while let Some((open_idx, open_len)) = find_next_tool_call_open(rest) {
        let after_open = &rest[open_idx + open_len..];
        let Some((close_idx, close_len)) = find_next_tool_call_close(after_open) else {
            return true;
        };
        if let Some((nested_open_idx, _)) = find_next_tool_call_open(&after_open[..close_idx]) {
            let _ = nested_open_idx;
            return true;
        }
        rest = &after_open[close_idx + close_len..];
    }
    false
}

/// Streaming-safe outcome of [`check_stop_sequences`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopMatchOutcome {
    /// No full stop sequence matched yet; bytes `[0..safe_emit_len]` are guaranteed free of any
    /// partial stop-sequence prefix AND `accumulated_text.is_char_boundary(safe_emit_len)` ALWAYS
    /// holds so `&accumulated_text[..safe_emit_len]` never panics.
    Continue { safe_emit_len: usize },
    /// Earliest stop sequence matched at valid UTF-8 char boundary `prefix_len`.
    Matched { prefix_len: usize, matched_stop: String },
}

/// Incremental `O(delta + max_stop_len)` variant of [`check_stop_sequences`] starting search at
/// `already_emitted_len.saturating_sub(max_stop_len)` snapped down to a valid UTF-8 char boundary.
#[must_use]
pub fn check_stop_sequences_incremental(
    accumulated_text: &str,
    already_emitted_len: usize,
    stop_sequences: &[String],
) -> StopMatchOutcome {
    if accumulated_text.is_empty() || stop_sequences.is_empty() {
        return StopMatchOutcome::Continue {
            safe_emit_len: accumulated_text.len(),
        };
    }

    let max_stop_len = stop_sequences.iter().map(String::len).max().unwrap_or(0);
    if max_stop_len == 0 {
        return StopMatchOutcome::Continue {
            safe_emit_len: accumulated_text.len(),
        };
    }
    let mut scan_start = already_emitted_len
        .min(accumulated_text.len())
        .saturating_sub(max_stop_len);
    while scan_start > 0 && !accumulated_text.is_char_boundary(scan_start) {
        scan_start -= 1;
    }
    let window = &accumulated_text[scan_start..];

    let mut earliest_match: Option<(usize, &str)> = None;
    for stop in stop_sequences {
        if stop.is_empty() {
            continue;
        }
        if let Some(rel_pos) = window.find(stop.as_str()) {
            let pos = scan_start + rel_pos;
            let replace = match earliest_match {
                None => true,
                Some((best_pos, _)) => pos < best_pos,
            };
            if replace {
                earliest_match = Some((pos, stop.as_str()));
            }
        }
    }
    if let Some((prefix_len, matched_stop)) = earliest_match {
        return StopMatchOutcome::Matched {
            prefix_len,
            matched_stop: matched_stop.to_owned(),
        };
    }

    let text_bytes = accumulated_text.as_bytes();
    let mut max_partial_len = 0usize;
    for stop in stop_sequences {
        let stop_bytes = stop.as_bytes();
        if stop_bytes.len() <= 1 {
            continue;
        }
        let max_k = (stop_bytes.len() - 1).min(text_bytes.len());
        for k in (1..=max_k).rev() {
            if k <= max_partial_len {
                break;
            }
            if text_bytes[text_bytes.len() - k..] == stop_bytes[..k] {
                max_partial_len = k;
                break;
            }
        }
    }

    let mut safe_emit_len = text_bytes.len().saturating_sub(max_partial_len);
    while safe_emit_len > 0 && !accumulated_text.is_char_boundary(safe_emit_len) {
        safe_emit_len -= 1;
    }
    StopMatchOutcome::Continue { safe_emit_len }
}

/// Evaluate streaming `stop_sequences` holdback & match with strict UTF-8 char-boundary safety.
#[must_use]
pub fn check_stop_sequences(accumulated_text: &str, stop_sequences: &[String]) -> StopMatchOutcome {
    check_stop_sequences_incremental(accumulated_text, 0, stop_sequences)
}

/// Extract structured [`BackendToolCall`] records from `<tool_call>...</tool_call>` and
/// `<|tool_call|>...</|tool_call|>` blocks, returning `(cleaned_visible_content, tool_calls)`.
#[must_use]
pub fn parse_structured_tool_calls(assistant_text: &str) -> (String, Vec<BackendToolCall>) {
    crate::tool_call_codec::parse_structured_tool_calls(assistant_text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_mini::json_escape_str;

    fn build_synthetic_tokenizer_json(array_merges: bool) -> String {
        let b2u = build_byte_to_unicode();
        let mut vocab_entries = Vec::new();
        for (b, &ch) in b2u.iter().enumerate() {
            let s = ch.to_string();
            vocab_entries.push(format!("{}: {}", json_escape_str(&s), b));
        }
        // Add merged tokens starting at 256
        let sp = b2u[usize::from(b' ')];
        let merged_tokens = [
            ("he".to_owned(), 256u32),
            ("ll".to_owned(), 257),
            ("hel".to_owned(), 258),
            ("hello".to_owned(), 259),
            (format!("{sp}w"), 260),
            (format!("{sp}wo"), 261),
            (format!("{sp}world"), 262),
            ("rl".to_owned(), 263),
            ("rld".to_owned(), 264),
        ];
        for (tok, id) in &merged_tokens {
            vocab_entries.push(format!("{}: {}", json_escape_str(tok), id));
        }

        let merge_pairs = [
            ("h".to_owned(), "e".to_owned()),
            ("l".to_owned(), "l".to_owned()),
            ("he".to_owned(), "l".to_owned()),
            ("he".to_owned(), "ll".to_owned()),
            ("r".to_owned(), "l".to_owned()),
            ("rl".to_owned(), "d".to_owned()),
            (sp.to_string(), "w".to_owned()),
            (format!("{sp}w"), "o".to_owned()),
            (format!("{sp}wo"), "rld".to_owned()),
        ];

        let merges_json: Vec<String> = merge_pairs
            .iter()
            .map(|(a, b)| {
                if array_merges {
                    format!("[{}, {}]", json_escape_str(a), json_escape_str(b))
                } else {
                    json_escape_str(&format!("{a} {b}"))
                }
            })
            .collect();

        format!(
            r#"{{
                "model": {{
                    "vocab": {{{}}},
                    "merges": [{}]
                }},
                "added_tokens": [
                    {{"id": 1000, "content": "<|im_start|>", "special": true}},
                    {{"id": 1001, "content": "<|im_end|>", "special": true}},
                    {{"id": 1002, "content": "<|tool_call|>", "special": true}},
                    {{"id": 1003, "content": "</tool_call>", "special": true}},
                    {{"id": 1004, "content": "<|endoftext|>", "special": true}},
                    {{"id": 1005, "content": "<think>", "special": true}},
                    {{"id": 1006, "content": "</think>", "special": true}},
                    {{"id": 1007, "content": "<tool_call>", "special": true}}
                ]
            }}"#,
            vocab_entries.join(", "),
            merges_json.join(", ")
        )
    }

    #[test]
    fn test_byte_to_unicode_bijection() {
        let b2u = build_byte_to_unicode();
        let u2b = build_unicode_to_byte(&b2u);
        for b in 0u8..=255u8 {
            let ch = b2u[usize::from(b)];
            assert_eq!(u2b[ch as usize], Some(b));
        }
        assert_eq!(b2u[usize::from(b' ')], '\u{0120}');
        assert_eq!(b2u[usize::from(b'\n')], '\u{010A}');
    }

    #[test]
    fn test_qwen36_pretokenization_exact_rules() {
        // Single-digit \p{N} splitting
        assert_eq!(
            pretokenize_qwen36_utf8("Qwen3.6 2026"),
            vec!["Qwen", "3", ".", "6", " ", "2", "0", "2", "6"]
        );
        // Case-insensitive English contractions
        assert_eq!(
            pretokenize_qwen36_utf8("I'm DON'T we'RE they'VE she'LL he'D it'S"),
            vec![
                "I", "'m", " DON", "'T", " we", "'RE", " they", "'VE", " she", "'LL", " he", "'D",
                " it", "'S"
            ]
        );
        // Whitespace lookahead \s+(?!\S) leaves 1 space for following word, \s*[\r\n]+ consumes up to last newline
        assert_eq!(
            pretokenize_qwen36_utf8("hello   world  \n  foo!\n\nbar"),
            vec!["hello", "  ", " world", "  \n", " ", " foo", "!\n\n", "bar"]
        );
        // Combining marks stay attached to letters
        assert_eq!(
            pretokenize_qwen36_utf8("cafe\u{0301} 42"),
            vec!["cafe\u{0301}", " ", "4", "2"]
        );
    }

    #[test]
    fn test_bpe_roundtrip_ascii_korean_thinking_and_both_merge_formats() {
        for array_merges in [false, true] {
            let json = build_synthetic_tokenizer_json(array_merges);
            let codec = TokenizerCodec::from_tokenizer_json(&json).expect("parse tokenizer");
            assert!(codec.interned_symbol_count() >= 256);

            let ids = codec.encode("hello world");
            assert!(ids.contains(&262), "expected merged ' world' token id 262");
            assert_eq!(codec.decode(&ids).expect("decode ascii"), "hello world");

            let korean = "안녕하세요, HPE-BrainOS 2026! 🚀";
            let kr_ids = codec.encode(korean);
            assert!(!kr_ids.is_empty());
            assert_eq!(codec.decode(&kr_ids).expect("decode korean"), korean);

            let chat = format_chatml_prompt(Some("System"), "hello world");
            assert!(chat.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
            let chat_think = format_chatml_prompt_with_thinking(None, "hello world", true);
            assert!(chat_think.ends_with("<|im_start|>assistant\n<think>\n"));

            let chat_ids = codec.encode(&chat);
            assert_eq!(chat_ids[0], 1000);
            assert!(chat_ids.contains(&1001));
            assert!(chat_ids.contains(&1005));
            assert!(chat_ids.contains(&1006));
            assert_eq!(
                codec
                    .decode_with_specials(&chat_ids, false)
                    .expect("decode with specials"),
                chat
            );
            let stripped = codec.decode(&chat_ids).expect("decode skip specials");
            assert!(!stripped.contains("<|im_start|>"));
            assert!(!stripped.contains("<think>"));
            assert!(stripped.contains("hello world"));
        }
    }

    #[test]
    fn test_reject_empty_bpe_merge_tokens() {
        for bad_merges in [r#"[" a"]"#, r#"["a "]"#, r#"[" "]"#, r#"[["", "a"]]"#, r#"[["a", ""]]"#] {
            let json = format!(
                r#"{{"model": {{"vocab": {{"a": 0}}, "merges": {bad_merges}}}}}"#
            );
            assert!(
                matches!(
                    TokenizerCodec::from_tokenizer_json(&json),
                    Err(TokenizerError::InvalidFormat(_))
                ),
                "expected empty merge token {bad_merges} to be rejected"
            );
        }
    }

    #[test]
    fn test_extract_dual_tool_calls_and_unclosed_detection() {
        let text = "확인합니다. <|tool_call|> status --json </tool_call> 완료 후 <tool_call>probe --mem</tool_call> alt <|tool_call|>git status</|tool_call|>";
        let calls = extract_tool_calls(text);
        assert_eq!(calls, vec!["status --json", "probe --mem", "git status"]);
        assert!(!has_unclosed_tool_call(text));

        assert!(has_unclosed_tool_call("prefix <|tool_call|>unclosed"));
        assert!(has_unclosed_tool_call("prefix <tool_call>unclosed"));
        assert!(has_unclosed_tool_call("<tool_call>outer <tool_call>inner</tool_call>"));
    }

    #[test]
    fn test_check_stop_sequences_korean_utf8_char_boundary_and_match() {
        // '가' = [0xEA, 0xB0, 0x80], '간' = [0xEA, 0xB0, 0x84]; shared 2-byte prefix MUST step back
        // to valid UTF-8 boundary and never slice mid-codepoint!
        let stops = vec!["간단종료".to_owned(), "\nEND".to_owned()];
        let acc = "테스트가";
        let outcome = check_stop_sequences(acc, &stops);
        match outcome {
            StopMatchOutcome::Continue { safe_emit_len } => {
                assert!(acc.is_char_boundary(safe_emit_len));
                let _ = &acc[..safe_emit_len]; // guaranteed non-panicking
            }
            StopMatchOutcome::Matched { .. } => panic!("should not match partial UTF-8"),
        }

        // Shared leading bytes with a 3-byte Korean stop sequence: '안'([0xEC,0x95,0x88]) vs '알'([0xEC,0x95,0x8C])
        let korean_stop = vec!["알림끝".to_owned()];
        let partial_kr = "출력안";
        if let StopMatchOutcome::Continue { safe_emit_len } =
            check_stop_sequences(partial_kr, &korean_stop)
        {
            assert!(partial_kr.is_char_boundary(safe_emit_len));
            assert_eq!(&partial_kr[..safe_emit_len], "출력안");
        } else {
            panic!("unexpected match");
        }

        // Partial holdback on ASCII stop
        let partial_ascii = "안녕하세요\nEN";
        assert_eq!(
            check_stop_sequences(partial_ascii, &stops),
            StopMatchOutcome::Continue {
                safe_emit_len: "안녕하세요".len(),
            }
        );

        // Earliest full match
        let matched = "안녕하세요간단종료\nEND";
        assert_eq!(
            check_stop_sequences(matched, &stops),
            StopMatchOutcome::Matched {
                prefix_len: "안녕하세요".len(),
                matched_stop: "간단종료".to_owned(),
            }
        );
    }

    #[test]
    fn test_parse_structured_tool_calls_json_function_and_safe_exec() {
        let text = concat!(
            "상태를 조회합니다.\n",
            "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\",\"limit\":20}}</tool_call>\n",
            "<|tool_call|>{\"function\":{\"name\":\"get_time\",\"arguments\":{\"tz\":\"KST\"}}}</|tool_call|>\n",
            "<tool_call>status --json</tool_call>"
        );
        let (visible, calls) = parse_structured_tool_calls(text);
        assert_eq!(visible, "상태를 조회합니다.");
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, r#"{"limit":20,"path":"Cargo.toml"}"#);
        assert_eq!(calls[1].id, "call_2");
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].arguments_json, r#"{"tz":"KST"}"#);
        assert_eq!(calls[2].id, "call_3");
        assert_eq!(calls[2].name, "saebyeok_exec");
        assert_eq!(calls[2].arguments_json, r#"{"cmd":"status --json"}"#);
    }
}
