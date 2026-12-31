// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Script-neutral `16K` / `32K` vocabulary shortlist builder (`build_universal_shortlist`)
//! combining priority control/stop/tool tokens, BPE merge-rank / Unigram scores, and an
//! inter-turn session `W-TinyLFU` ring with periodic bitwise `>>= 1` aging
//! (`docs/ETHOS.md` Clause 18; `#![forbid(unsafe_code)]`, `0` OS I/O, `0` script-specific literals).

use core::cmp::Ordering;

use crate::tokenizer::{
    TokenizerCodec, CHATML_ENDOFTEXT, CHATML_IM_END, CHATML_IM_START, THINK_CLOSE, THINK_OPEN,
    TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN, TOOL_CALL_OPEN_XML,
};

pub const SHORTLIST_CAP_16K_TOTAL: usize = 16_384;
pub const SHORTLIST_CAP_16K_STATIC: usize = 15_360;
pub const SHORTLIST_CAP_16K_SESSION_RING: usize = 1_024;

pub const SHORTLIST_CAP_32K_TOTAL: usize = 32_768;
pub const SHORTLIST_CAP_32K_STATIC: usize = 16_384;
pub const SHORTLIST_CAP_32K_SESSION_RING: usize = 16_384;

pub const SESSION_SHORTLIST_DECAY_WINDOW: u64 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShortlistCap {
    #[default]
    Cap16K,
    Cap32K,
}

impl ShortlistCap {
    #[must_use]
    pub const fn total_cap(self) -> usize {
        match self {
            Self::Cap16K => SHORTLIST_CAP_16K_TOTAL,
            Self::Cap32K => SHORTLIST_CAP_32K_TOTAL,
        }
    }

    #[must_use]
    pub const fn static_rank_budget(self) -> usize {
        match self {
            Self::Cap16K => SHORTLIST_CAP_16K_STATIC,
            Self::Cap32K => SHORTLIST_CAP_32K_STATIC,
        }
    }

    #[must_use]
    pub const fn session_ring_budget(self) -> usize {
        match self {
            Self::Cap16K => SHORTLIST_CAP_16K_SESSION_RING,
            Self::Cap32K => SHORTLIST_CAP_32K_SESSION_RING,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SessionRingSlot {
    token_id: u32,
    freq: u16,
    last_step: u64,
}

/// Bounded inter-turn session `W-TinyLFU` token ring (`1,024` slots for `Cap16K`, `16,384` for `Cap32K`).
#[derive(Debug, Clone)]
pub struct SessionShortlistRing {
    capacity: usize,
    decay_window: u64,
    observed_steps: u64,
    slots: Vec<SessionRingSlot>,
    doorkeeper_bits: [u64; 32],
}

impl SessionShortlistRing {
    #[must_use]
    pub fn for_cap(cap: ShortlistCap) -> Self {
        Self::with_capacity(cap.session_ring_budget(), SESSION_SHORTLIST_DECAY_WINDOW)
    }

    #[must_use]
    pub fn with_capacity(capacity: usize, decay_window: u64) -> Self {
        let cap_clamped = capacity.max(1);
        Self {
            capacity: cap_clamped,
            decay_window: decay_window.max(16),
            observed_steps: 0,
            slots: Vec::with_capacity(cap_clamped),
            doorkeeper_bits: [0u64; 32],
        }
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn doorkeeper_touch(&mut self, token_id: u32) -> u16 {
        let h = token_id.wrapping_mul(0x9E37_79B9);
        let bit_idx = ((h >> 21) & 2047) as usize;
        let word = bit_idx >> 6;
        let mask = 1u64 << (bit_idx & 63);
        let was_set = (self.doorkeeper_bits[word] & mask) != 0;
        self.doorkeeper_bits[word] |= mask;
        if was_set {
            2
        } else {
            1
        }
    }

    fn maybe_decay(&mut self) {
        if self.observed_steps % self.decay_window == 0 {
            for slot in &mut self.slots {
                slot.freq = (slot.freq >> 1).max(1);
            }
            self.doorkeeper_bits = [0u64; 32];
        }
    }

    pub fn observe_token(&mut self, token_id: u32, vocab_size: usize) {
        if (token_id as usize) >= vocab_size {
            return;
        }
        self.observed_steps = self.observed_steps.saturating_add(1);
        self.maybe_decay();

        if let Some(existing) = self.slots.iter_mut().find(|s| s.token_id == token_id) {
            existing.freq = existing.freq.saturating_add(1);
            existing.last_step = self.observed_steps;
            return;
        }

        let cand_freq = self.doorkeeper_touch(token_id);
        if self.slots.len() < self.capacity {
            self.slots.push(SessionRingSlot {
                token_id,
                freq: cand_freq,
                last_step: self.observed_steps,
            });
            return;
        }

        if let Some((victim_idx, victim)) = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| (s.freq, s.last_step))
        {
            if cand_freq >= victim.freq {
                self.slots[victim_idx] = SessionRingSlot {
                    token_id,
                    freq: cand_freq,
                    last_step: self.observed_steps,
                };
            }
        }
    }

    pub fn observe_tokens(&mut self, token_ids: &[u32], vocab_size: usize) {
        for &id in token_ids {
            self.observe_token(id, vocab_size);
        }
    }

    #[must_use]
    pub fn ranked_token_ids(&self) -> Vec<u32> {
        let mut copy = self.slots.clone();
        copy.sort_by(|a, b| {
            b.freq
                .cmp(&a.freq)
                .then_with(|| b.last_step.cmp(&a.last_step))
                .then_with(|| a.token_id.cmp(&b.token_id))
        });
        copy.into_iter().map(|s| s.token_id).collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UniversalShortlistSpec<'a> {
    pub vocab_size: usize,
    pub cap: ShortlistCap,
    pub priority_control_ids: &'a [u32],
    pub bpe_merge_ranks: Option<&'a [u32]>,
    pub unigram_scores: Option<&'a [f32]>,
    pub valid_vocab_mask: Option<&'a [bool]>,
    pub session_ring: Option<&'a SessionShortlistRing>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniversalShortlist {
    pub cap: ShortlistCap,
    pub token_ids: Vec<u32>,
    pub control_tokens_included: usize,
    pub static_rank_tokens_included: usize,
    pub session_ring_tokens_included: usize,
}

impl UniversalShortlist {
    #[must_use]
    pub fn len(&self) -> usize {
        self.token_ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    #[must_use]
    pub fn contains_token(&self, token_id: u32) -> bool {
        self.token_ids.contains(&token_id)
    }
}

fn build_static_rank_order(spec: &UniversalShortlistSpec<'_>, is_valid: &[bool]) -> Vec<u32> {
    let n = spec.vocab_size;
    let mut ids: Vec<u32> = (0..n).filter(|&i| is_valid[i]).map(|i| i as u32).collect();

    if let Some(scores) = spec.unigram_scores {
        if scores.len() >= n {
            ids.sort_by(|&a, &b| {
                let sa = scores[a as usize];
                let sb = scores[b as usize];
                let fa = if sa.is_finite() {
                    sa
                } else {
                    f32::NEG_INFINITY
                };
                let fb = if sb.is_finite() {
                    sb
                } else {
                    f32::NEG_INFINITY
                };
                fb.partial_cmp(&fa)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            return ids;
        }
    }

    if let Some(ranks) = spec.bpe_merge_ranks {
        if ranks.len() >= n {
            ids.sort_by(|&a, &b| {
                let ra = if a < 256 {
                    0
                } else {
                    ranks[a as usize].saturating_add(1)
                };
                let rb = if b < 256 {
                    0
                } else {
                    ranks[b as usize].saturating_add(1)
                };
                ra.cmp(&rb).then_with(|| a.cmp(&b))
            });
            return ids;
        }
    }

    ids
}

#[must_use]
pub fn build_universal_shortlist(spec: &UniversalShortlistSpec<'_>) -> UniversalShortlist {
    if spec.vocab_size == 0 {
        return UniversalShortlist {
            cap: spec.cap,
            token_ids: Vec::new(),
            control_tokens_included: 0,
            static_rank_tokens_included: 0,
            session_ring_tokens_included: 0,
        };
    }

    let is_valid: Vec<bool> = match spec.valid_vocab_mask {
        Some(mask) if mask.len() >= spec.vocab_size => mask[..spec.vocab_size].to_vec(),
        _ => vec![true; spec.vocab_size],
    };

    let total_limit = spec.cap.total_cap().min(spec.vocab_size);
    let static_budget = spec.cap.static_rank_budget().min(total_limit);
    let session_budget = spec.cap.session_ring_budget();

    let mut seen = vec![false; spec.vocab_size];
    let mut token_ids = Vec::with_capacity(total_limit);

    let mut control_count = 0usize;
    for &raw_id in spec.priority_control_ids {
        let idx = raw_id as usize;
        if idx < spec.vocab_size && is_valid[idx] && !seen[idx] && token_ids.len() < static_budget {
            seen[idx] = true;
            token_ids.push(raw_id);
            control_count += 1;
        }
    }

    let ranked_static = build_static_rank_order(spec, &is_valid);
    let mut static_cursor = 0usize;
    let mut static_count = 0usize;
    while static_cursor < ranked_static.len() && token_ids.len() < static_budget {
        let id = ranked_static[static_cursor];
        static_cursor += 1;
        let idx = id as usize;
        if !seen[idx] {
            seen[idx] = true;
            token_ids.push(id);
            static_count += 1;
        }
    }

    let mut session_count = 0usize;
    if let Some(ring) = spec.session_ring {
        for id in ring.ranked_token_ids() {
            if session_count >= session_budget || token_ids.len() >= total_limit {
                break;
            }
            let idx = id as usize;
            if idx < spec.vocab_size && is_valid[idx] && !seen[idx] {
                seen[idx] = true;
                token_ids.push(id);
                session_count += 1;
            }
        }
    }

    while static_cursor < ranked_static.len() && token_ids.len() < total_limit {
        let id = ranked_static[static_cursor];
        static_cursor += 1;
        let idx = id as usize;
        if !seen[idx] {
            seen[idx] = true;
            token_ids.push(id);
            static_count += 1;
        }
    }

    UniversalShortlist {
        cap: spec.cap,
        token_ids,
        control_tokens_included: control_count,
        static_rank_tokens_included: static_count,
        session_ring_tokens_included: session_count,
    }
}

#[must_use]
pub fn build_universal_shortlist_for_tokenizer(
    tokenizer: &TokenizerCodec,
    vocab_size: usize,
    cap: ShortlistCap,
    session_ring: Option<&SessionShortlistRing>,
) -> UniversalShortlist {
    let effective_vocab = vocab_size.max(tokenizer.vocab_size());
    let mut control_ids = Vec::new();
    for marker in [
        CHATML_IM_START,
        CHATML_IM_END,
        CHATML_ENDOFTEXT,
        THINK_OPEN,
        THINK_CLOSE,
        TOOL_CALL_OPEN,
        TOOL_CALL_OPEN_XML,
        TOOL_CALL_CLOSE,
        TOOL_CALL_CLOSE_ALT,
        "\n",
        "{",
        "}",
        "\"",
    ] {
        if let Some(id) = tokenizer.token_to_id(marker) {
            control_ids.push(id);
        }
        for id in tokenizer.encode(marker) {
            control_ids.push(id);
        }
    }
    for id in 0..(effective_vocab as u32) {
        if tokenizer.is_special_id(id) {
            control_ids.push(id);
        }
    }
    let valid_mask: Vec<bool> = (0..effective_vocab)
        .map(|i| tokenizer.id_to_token(i as u32).is_some())
        .collect();

    build_universal_shortlist(&UniversalShortlistSpec {
        vocab_size: effective_vocab,
        cap,
        priority_control_ids: &control_ids,
        bpe_merge_ranks: None,
        unigram_scores: None,
        valid_vocab_mask: Some(&valid_mask),
        session_ring,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cap16k_and_cap32k_budgets_and_session_wtinylfu_promotion() {
        assert_eq!(ShortlistCap::Cap16K.total_cap(), 16_384);
        assert_eq!(ShortlistCap::Cap16K.static_rank_budget(), 15_360);
        assert_eq!(ShortlistCap::Cap16K.session_ring_budget(), 1_024);

        let vocab_size = 65_536usize;
        let mut ring = SessionShortlistRing::for_cap(ShortlistCap::Cap16K);
        for tok in 50_000u32..50_600u32 {
            ring.observe_token(tok, vocab_size);
            ring.observe_token(tok, vocab_size);
        }

        let control = [65_500u32, 65_501u32, 65_502u32];
        let sl = build_universal_shortlist(&UniversalShortlistSpec {
            vocab_size,
            cap: ShortlistCap::Cap16K,
            priority_control_ids: &control,
            bpe_merge_ranks: None,
            unigram_scores: None,
            valid_vocab_mask: None,
            session_ring: Some(&ring),
        });
        assert_eq!(sl.len(), 16_384);
        assert_eq!(sl.control_tokens_included, 3);
        assert_eq!(sl.session_ring_tokens_included, 600);
    }
}
