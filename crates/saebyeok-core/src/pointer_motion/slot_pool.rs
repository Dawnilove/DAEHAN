// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-actor `OverlaySlotPool` (`1..=16` bounded slots, deterministic primary slot `0` & LRU).

use super::overlay_core::{
    clamp_max_slots, LifecyclePhase, OverlayCore, OverlayEvent, OverlayKind, DEFAULT_ACTOR_ID,
    DEFAULT_OVERLAY_SLOTS, HARD_MAX_SLOTS, MIN_OVERLAY_SLOTS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotMeta<'a> {
    pub actor_id: &'a str,
    pub phase: LifecyclePhase,
    pub last_used_seq: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotChoice {
    pub index: usize,
    pub reused_same_actor: bool,
    pub evicted_other: bool,
}

#[must_use]
pub fn select_slot_index(
    slots: &[Option<SlotMeta<'_>>],
    active_max_slots: usize,
    actor_id: &str,
) -> SlotChoice {
    let cap = active_max_slots
        .clamp(MIN_OVERLAY_SLOTS, HARD_MAX_SLOTS)
        .min(slots.len())
        .max(1);

    for (i, slot) in slots.iter().enumerate().take(cap) {
        if let Some(meta) = slot {
            if meta.actor_id == actor_id {
                return SlotChoice {
                    index: i,
                    reused_same_actor: true,
                    evicted_other: false,
                };
            }
        }
    }

    if actor_id == DEFAULT_ACTOR_ID {
        return SlotChoice {
            index: 0,
            reused_same_actor: false,
            evicted_other: slots[0].is_some(),
        };
    }

    let order = (1..cap).chain(core::iter::once(0));

    for i in order.clone() {
        if slots[i].is_none() {
            return SlotChoice {
                index: i,
                reused_same_actor: false,
                evicted_other: false,
            };
        }
    }

    for target_phase in [
        LifecyclePhase::Inactive,
        LifecyclePhase::Fading,
        LifecyclePhase::Active,
    ] {
        let mut best: Option<(usize, u64, bool)> = None;
        for i in order.clone() {
            if let Some(meta) = slots[i] {
                if meta.phase == target_phase {
                    let key = (meta.last_used_seq, i == 0);
                    let better = match best {
                        None => true,
                        Some((_, bseq, bzero)) => key < (bseq, bzero),
                    };
                    if better {
                        best = Some((i, meta.last_used_seq, i == 0));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best {
            return SlotChoice {
                index: idx,
                reused_same_actor: false,
                evicted_other: true,
            };
        }
    }

    SlotChoice {
        index: 0,
        reused_same_actor: false,
        evicted_other: slots[0].is_some(),
    }
}

#[derive(Debug, Clone)]
pub struct PureSlot {
    pub actor_id: String,
    pub ordinal: u8,
    pub core: OverlayCore,
    pub last_used_seq: u64,
}

#[derive(Debug, Clone)]
pub struct OverlaySlotPool {
    enabled: bool,
    active_max_slots: usize,
    seq: u64,
    slots: [Option<PureSlot>; HARD_MAX_SLOTS],
}

impl Default for OverlaySlotPool {
    fn default() -> Self {
        Self::new(DEFAULT_OVERLAY_SLOTS)
    }
}

impl OverlaySlotPool {
    #[must_use]
    pub fn new(max_slots: usize) -> Self {
        Self {
            enabled: true,
            active_max_slots: clamp_max_slots(max_slots as i64),
            seq: 0,
            slots: core::array::from_fn(|_| None),
        }
    }

    #[must_use]
    pub const fn active_max_slots(&self) -> usize {
        self.active_max_slots
    }

    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub fn allocated_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    #[must_use]
    pub fn any_needs_tick(&self) -> bool {
        self.enabled && self.slots.iter().flatten().any(|s| s.core.needs_tick())
    }

    #[must_use]
    pub fn slot(&self, idx: usize) -> Option<&PureSlot> {
        self.slots.get(idx).and_then(|s| s.as_ref())
    }

    #[must_use]
    pub fn slot_by_actor(&self, actor_id: &str) -> Option<(usize, &PureSlot)> {
        self.slots
            .iter()
            .enumerate()
            .take(self.active_max_slots)
            .find_map(|(i, s)| s.as_ref().filter(|sl| sl.actor_id == actor_id).map(|sl| (i, sl)))
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        for slot in self.slots.iter_mut().flatten() {
            slot.core.set_enabled(enabled);
        }
    }

    pub fn set_max_slots(&mut self, max_slots: usize) -> Vec<usize> {
        let clamped = clamp_max_slots(max_slots as i64);
        self.active_max_slots = clamped;
        let mut dropped = Vec::new();
        for idx in clamped..HARD_MAX_SLOTS {
            if let Some(mut old) = self.slots[idx].take() {
                old.core.force_hide();
                dropped.push(idx);
            }
        }
        dropped
    }

    pub fn force_hide_all(&mut self) {
        for slot in self.slots.iter_mut().flatten() {
            slot.core.force_hide();
        }
    }

    pub fn step(&mut self, dt_ms: f32) {
        if !self.enabled || !dt_ms.is_finite() {
            return;
        }
        for slot in self.slots.iter_mut().take(self.active_max_slots).flatten() {
            slot.core.step(dt_ms);
        }
    }

    pub fn apply(&mut self, ev: OverlayEvent) -> Option<usize> {
        if let Some(ms) = ev.max_slots {
            self.set_max_slots(ms);
        }
        if let Some(en) = ev.enabled {
            self.set_enabled(en);
            if !en {
                return None;
            }
        }
        if ev.kind == OverlayKind::Hide {
            match ev.actor_id.as_deref() {
                None => self.force_hide_all(),
                Some(actor) => {
                    for slot in self.slots.iter_mut().take(self.active_max_slots).flatten() {
                        if slot.actor_id == actor {
                            slot.core.force_hide();
                            break;
                        }
                    }
                }
            }
            return None;
        }
        if !self.enabled {
            return None;
        }

        let actor_id = ev.effective_actor_id().to_owned();
        let metas: [Option<SlotMeta<'_>>; HARD_MAX_SLOTS] = core::array::from_fn(|i| {
            self.slots[i].as_ref().map(|s| SlotMeta {
                actor_id: s.actor_id.as_str(),
                phase: s.core.phase,
                last_used_seq: s.last_used_seq,
            })
        });
        let choice = select_slot_index(&metas, self.active_max_slots, &actor_id);
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;

        let slot = match &mut self.slots[choice.index] {
            Some(existing) => {
                if choice.evicted_other {
                    existing.core = OverlayCore::new();
                    existing.core.set_enabled(self.enabled);
                    existing.actor_id = actor_id;
                }
                existing.last_used_seq = seq;
                existing
            }
            none_slot => {
                let mut core = OverlayCore::new();
                core.set_enabled(self.enabled);
                *none_slot = Some(PureSlot {
                    actor_id,
                    ordinal: (choice.index + 1) as u8,
                    core,
                    last_used_seq: seq,
                });
                none_slot.as_mut().expect("just inserted")
            }
        };
        slot.core.apply(ev);
        Some(choice.index)
    }
}
