// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 10 zero-allocation weight-free `CausalSuffixAutomatonDrafter` (`SAM`) upgraded with
//! `O(1)` open-addressed `(state, token) -> edge_idx` transition hashing, redundant traversal
//! elimination in `query_draft_into`, and edge-pool exhaustion reset guard (`0 B` hot-loop alloc).

/// Default causal ring capacity (`4096` committed tokens).
pub const SAM_DEFAULT_MAX_RING: usize = 4096;
/// Pre-allocated SAM state table capacity (`8200 >= 2 * 4096`).
pub const SAM_DEFAULT_MAX_STATES: usize = 8200;
/// Fixed bigram anchor history depth per `(tok_a, tok_b)` key.
pub const SAM_BIGRAM_BUCKET_DEPTH: usize = 6;

const SAM_NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct SamEdge {
    tok: u32,
    to: u32,
    next_edge: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SamTransSlot {
    /// `0` means empty; otherwise `state + 1`.
    state_plus1: u32,
    tok: u32,
    edge_idx: u32,
}

#[derive(Debug, Clone, Copy)]
struct SamBigramBucket {
    key_a: u32,
    key_b: u32,
    positions: [u32; SAM_BIGRAM_BUCKET_DEPTH],
    len: u8,
    occupied: bool,
}

impl Default for SamBigramBucket {
    fn default() -> Self {
        Self {
            key_a: 0,
            key_b: 0,
            positions: [0u32; SAM_BIGRAM_BUCKET_DEPTH],
            len: 0,
            occupied: false,
        }
    }
}

#[inline]
const fn mix_u64_pair(hi: u32, lo: u32) -> usize {
    let mut x = ((hi as u64) << 32) | (lo as u64);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    x as usize
}

/// Zero-allocation weight-free causal Suffix Automaton (SAM) drafter over prompt + committed
/// tokens `[1..t]` with `O(1)` open-addressed transition hashing.
#[derive(Debug, Clone)]
pub struct CausalSuffixAutomatonDrafter {
    max_ring: usize,
    tokens: Vec<u32>,
    tokens_len: usize,
    tail_scratch: Vec<u32>,
    // Fixed SAM state tables (`len == max_states`)
    head_edge: Vec<u32>,
    link: Vec<i32>,
    length: Vec<u32>,
    last_endpos: Vec<i32>,
    num_states: usize,
    last_state: usize,
    // Fixed SAM edge pool + O(1) open-addressed (state, tok) -> edge_idx table
    edges: Vec<SamEdge>,
    num_edges: usize,
    trans_table: Vec<SamTransSlot>,
    trans_mask: usize,
    occupied_trans_slots: Vec<u32>,
    occupied_trans_count: usize,
    // Power-of-two open-addressed bigram anchor table (`cap >= 2 * max_ring`, fixed `[u32; 6]`)
    bigram_table: Vec<SamBigramBucket>,
    bigram_mask: usize,
    occupied_slots: Vec<u32>,
    occupied_count: usize,
}

impl Default for CausalSuffixAutomatonDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl CausalSuffixAutomatonDrafter {
    /// Construct a drafter with canonical `max_ring = 4096` and `max_states = 8200`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(SAM_DEFAULT_MAX_RING, SAM_DEFAULT_MAX_STATES)
    }

    /// Construct a drafter with custom `max_ring` and `max_states`.
    #[must_use]
    pub fn with_capacity(max_ring: usize, max_states: usize) -> Self {
        let eff_ring = max_ring.max(8);
        let eff_states = max_states.max(eff_ring.saturating_mul(2).saturating_add(8));
        let eff_edges = eff_ring.saturating_mul(4).saturating_add(128);
        let trans_cap = eff_edges.saturating_mul(2).next_power_of_two().max(64);
        let bigram_cap = eff_ring.saturating_mul(2).next_power_of_two().max(16);

        let mut head_edge = vec![SAM_NONE; eff_states];
        let mut link = vec![0i32; eff_states];
        let mut length = vec![0u32; eff_states];
        let mut last_endpos = vec![-1i32; eff_states];
        head_edge[0] = SAM_NONE;
        link[0] = -1;
        length[0] = 0;
        last_endpos[0] = -1;

        Self {
            max_ring: eff_ring,
            tokens: vec![0u32; eff_ring],
            tokens_len: 0,
            tail_scratch: vec![0u32; eff_ring],
            head_edge,
            link,
            length,
            last_endpos,
            num_states: 1,
            last_state: 0,
            edges: vec![
                SamEdge {
                    tok: 0,
                    to: 0,
                    next_edge: SAM_NONE,
                };
                eff_edges
            ],
            num_edges: 0,
            trans_table: vec![SamTransSlot::default(); trans_cap],
            trans_mask: trans_cap - 1,
            occupied_trans_slots: vec![0u32; eff_edges],
            occupied_trans_count: 0,
            bigram_table: vec![SamBigramBucket::default(); bigram_cap],
            bigram_mask: bigram_cap - 1,
            occupied_slots: vec![0u32; eff_ring.saturating_add(16)],
            occupied_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens_len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens_len == 0
    }

    /// Clear all SAM states, `O(1)` transition hash slots, and bigram anchors in-place (`0 B` alloc).
    pub fn clear(&mut self) {
        self.tokens_len = 0;
        self.num_states = 1;
        self.last_state = 0;
        self.num_edges = 0;
        self.head_edge[0] = SAM_NONE;
        self.link[0] = -1;
        self.length[0] = 0;
        self.last_endpos[0] = -1;

        for i in 0..self.occupied_trans_count {
            let slot = self.occupied_trans_slots[i] as usize;
            self.trans_table[slot].state_plus1 = 0;
        }
        self.occupied_trans_count = 0;

        for i in 0..self.occupied_count {
            let slot = self.occupied_slots[i] as usize;
            self.bigram_table[slot].occupied = false;
            self.bigram_table[slot].len = 0;
        }
        self.occupied_count = 0;
    }

    /// `O(1)` open-addressed `(state, tok) -> edge_idx` transition lookup.
    #[inline]
    fn find_edge(&self, state: usize, tok: u32) -> Option<usize> {
        let sp1 = (state as u32).wrapping_add(1);
        let mut idx = mix_u64_pair(sp1, tok) & self.trans_mask;
        let max_probes = self.trans_table.len();
        for _ in 0..max_probes {
            let slot = self.trans_table[idx];
            if slot.state_plus1 == 0 {
                return None;
            }
            if slot.state_plus1 == sp1 && slot.tok == tok {
                return Some(slot.edge_idx as usize);
            }
            idx = (idx + 1) & self.trans_mask;
        }
        None
    }

    /// `O(1)` `(state, tok) -> next_state` transition lookup.
    #[inline]
    #[must_use]
    pub fn find_transition(&self, state: usize, tok: u32) -> Option<usize> {
        self.find_edge(state, tok)
            .map(|e_idx| self.edges[e_idx].to as usize)
    }

    #[inline]
    fn push_edge(&mut self, state: usize, tok: u32, to: usize) {
        if self.num_edges >= self.edges.len() {
            return;
        }
        let e_idx = self.num_edges;
        self.num_edges += 1;
        self.edges[e_idx] = SamEdge {
            tok,
            to: to as u32,
            next_edge: self.head_edge[state],
        };
        self.head_edge[state] = e_idx as u32;

        let sp1 = (state as u32).wrapping_add(1);
        let mut idx = mix_u64_pair(sp1, tok) & self.trans_mask;
        let max_probes = self.trans_table.len();
        for _ in 0..max_probes {
            let slot = &mut self.trans_table[idx];
            if slot.state_plus1 == 0 {
                slot.state_plus1 = sp1;
                slot.tok = tok;
                slot.edge_idx = e_idx as u32;
                if self.occupied_trans_count < self.occupied_trans_slots.len() {
                    self.occupied_trans_slots[self.occupied_trans_count] = idx as u32;
                    self.occupied_trans_count += 1;
                }
                return;
            }
            if slot.state_plus1 == sp1 && slot.tok == tok {
                slot.edge_idx = e_idx as u32;
                return;
            }
            idx = (idx + 1) & self.trans_mask;
        }
    }

    #[inline]
    fn insert_bigram_pos(&mut self, key_a: u32, key_b: u32, end_pos: u32) {
        let mut idx = mix_u64_pair(key_a, key_b) & self.bigram_mask;
        let max_probes = self.bigram_table.len();
        for _ in 0..max_probes {
            let bucket = &mut self.bigram_table[idx];
            if !bucket.occupied {
                bucket.occupied = true;
                bucket.key_a = key_a;
                bucket.key_b = key_b;
                bucket.positions[0] = end_pos;
                bucket.len = 1;
                if self.occupied_count < self.occupied_slots.len() {
                    self.occupied_slots[self.occupied_count] = idx as u32;
                    self.occupied_count += 1;
                }
                return;
            }
            if bucket.key_a == key_a && bucket.key_b == key_b {
                let len = bucket.len as usize;
                if len < SAM_BIGRAM_BUCKET_DEPTH {
                    bucket.positions[len] = end_pos;
                    bucket.len = (len + 1) as u8;
                } else {
                    for i in 0..(SAM_BIGRAM_BUCKET_DEPTH - 1) {
                        bucket.positions[i] = bucket.positions[i + 1];
                    }
                    bucket.positions[SAM_BIGRAM_BUCKET_DEPTH - 1] = end_pos;
                }
                return;
            }
            idx = (idx + 1) & self.bigram_mask;
        }
    }

    #[inline]
    fn lookup_bigram(&self, key_a: u32, key_b: u32) -> Option<&SamBigramBucket> {
        let mut idx = mix_u64_pair(key_a, key_b) & self.bigram_mask;
        let max_probes = self.bigram_table.len();
        for _ in 0..max_probes {
            let bucket = &self.bigram_table[idx];
            if !bucket.occupied {
                return None;
            }
            if bucket.key_a == key_a && bucket.key_b == key_b {
                return Some(bucket);
            }
            idx = (idx + 1) & self.bigram_mask;
        }
        None
    }

    fn reset_from_tail(&mut self) {
        let keep_len = self.max_ring / 2;
        let start = self.tokens_len.saturating_sub(keep_len);
        let actual_keep = self.tokens_len - start;
        self.tail_scratch[..actual_keep].copy_from_slice(&self.tokens[start..self.tokens_len]);
        self.clear();
        for i in 0..actual_keep {
            let tok = self.tail_scratch[i];
            self.insert_token_unchecked(tok);
        }
    }

    /// Strictly causal append of one prompt or verified/committed token (`0 B` heap allocation).
    pub fn insert_token(&mut self, tok: u32) {
        if self.tokens_len >= self.max_ring
            || self.num_states + 2 >= self.head_edge.len()
            || self.num_edges.saturating_add(self.tokens_len).saturating_add(8) >= self.edges.len()
        {
            self.reset_from_tail();
        }
        self.insert_token_unchecked(tok);
    }

    fn insert_token_unchecked(&mut self, tok: u32) {
        let pos = self.tokens_len;
        self.tokens[pos] = tok;
        self.tokens_len += 1;

        let cur = self.num_states;
        self.num_states += 1;
        self.head_edge[cur] = SAM_NONE;
        self.length[cur] = self.length[self.last_state] + 1;
        self.link[cur] = 0;
        self.last_endpos[cur] = pos as i32;

        let mut p: i32 = self.last_state as i32;
        while p != -1 && self.find_edge(p as usize, tok).is_none() {
            let pu = p as usize;
            if pu > 0 && pos > 0 {
                self.last_endpos[pu] = (pos - 1) as i32;
            }
            self.push_edge(pu, tok, cur);
            p = self.link[pu];
        }

        if p == -1 {
            self.link[cur] = 0;
        } else {
            let pu = p as usize;
            let q = self.find_transition(pu, tok).unwrap_or(0);
            if self.length[pu] + 1 == self.length[q] {
                if pos > 0 {
                    self.last_endpos[pu] = (pos - 1) as i32;
                }
                self.link[cur] = q as i32;
            } else {
                let clone = self.num_states;
                self.num_states += 1;
                self.head_edge[clone] = SAM_NONE;
                self.length[clone] = self.length[pu] + 1;
                self.link[clone] = self.link[q];
                self.last_endpos[clone] = self.last_endpos[q];

                let mut e = self.head_edge[q];
                while e != SAM_NONE {
                    let edge = self.edges[e as usize];
                    self.push_edge(clone, edge.tok, edge.to as usize);
                    e = edge.next_edge;
                }

                let mut pp = p;
                while pp != -1 {
                    let ppu = pp as usize;
                    if let Some(edge_idx) = self.find_edge(ppu, tok) {
                        if self.edges[edge_idx].to as usize == q {
                            self.edges[edge_idx].to = clone as u32;
                            pp = self.link[ppu];
                            continue;
                        }
                    }
                    break;
                }

                self.link[q] = clone as i32;
                self.link[cur] = clone as i32;
            }
        }

        self.last_state = cur;
        if pos >= 2 {
            self.insert_bigram_pos(self.tokens[pos - 2], self.tokens[pos - 1], (pos - 1) as u32);
        }
    }

    /// Match the longest causal suffix of `tokens[0..n]` appearing earlier in `tokens[0..n-1]`
    /// via fixed `[u32; 6]` bigram anchor buckets, writing up to `max_draft` continuation tokens
    /// into `out_drafts` (`0 B` heap allocation, `0` redundant SAM re-traversal).
    #[must_use]
    pub fn query_draft_into(
        &self,
        max_draft: usize,
        max_match_window: usize,
        out_drafts: &mut [u32],
    ) -> (usize, usize) {
        let n = self.tokens_len;
        let eff_max_draft = max_draft.min(out_drafts.len());
        if n < 3 || eff_max_draft == 0 || max_match_window < 2 {
            return (0, 0);
        }

        let Some(bucket) = self.lookup_bigram(self.tokens[n - 2], self.tokens[n - 1]) else {
            return (0, 0);
        };
        let cand_len = bucket.len as usize;
        if cand_len == 0 {
            return (0, 0);
        }

        let w = max_match_window.min(n - 1);
        let mut best_len = 0usize;
        let mut best_end = usize::MAX;

        for ci in (0..cand_len).rev() {
            let end_inclusive = bucket.positions[ci] as usize;
            if end_inclusive + 1 >= n {
                continue;
            }
            let max_k = w.min(end_inclusive + 1);
            let mut k = 2usize;
            while k < max_k && self.tokens[end_inclusive - k] == self.tokens[n - 1 - k] {
                k += 1;
            }
            if k > best_len {
                best_len = k;
                best_end = end_inclusive + 1;
                if best_len == w {
                    break;
                }
            }
        }

        if best_len < 2 || best_end >= n {
            return (0, 0);
        }

        let copy_end = n.min(best_end + eff_max_draft);
        let count = copy_end - best_end;
        out_drafts[..count].copy_from_slice(&self.tokens[best_end..copy_end]);
        (best_len, count)
    }
}
