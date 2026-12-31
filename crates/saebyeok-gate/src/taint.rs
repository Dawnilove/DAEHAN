// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Monotonic taint lattice (`Clean -> Tainted` only) and per-session taint state
//! with mandatory `Tier3ExternalSensitive` operator approval (`GATE-02`).

/// Maximum recorded taint-transition history entries per session (prevents unbounded growth).
pub const MAX_TAINT_HISTORY_PER_SESSION: usize = 64;

/// Monotonic taint lattice (`Clean -> Tainted` only; declassification is intentionally impossible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaintTag {
    Clean,
    Tainted,
}

impl TaintTag {
    /// Lattice join operator: strictly monotonic (`Clean ⊔ Clean = Clean`, otherwise `Tainted`).
    #[inline]
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (TaintTag::Clean, TaintTag::Clean) => TaintTag::Clean,
            _ => TaintTag::Tainted,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_tainted(self) -> bool {
        matches!(self, TaintTag::Tainted)
    }
}

/// Risk tier for every closed `ActionPacket`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActionTier {
    /// Read telemetry / read-only closed inspection (autonomous).
    Tier0ReadTelemetry,
    /// Ephemeral scratch writes confined to scratch root (autonomous).
    Tier1ScratchWrite,
    /// System file/service mutation (`TxJournal` required; HMAC approval required if `Tainted`).
    Tier2SystemMutate,
    /// External send / sensitive path access (HMAC approval ALWAYS required regardless of taint).
    Tier3ExternalSensitive,
}

/// Untrusted input sources that unconditionally transition a session to `Tainted`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaintSource {
    ExternalFileRead,
    SystemLogRead,
    UntrustedScratchRead,
    AtSpiQuery,
    ExternalNetworkRead,
}

/// Per-session monotonic taint tracker (`Clean -> Tainted` only).
#[derive(Debug, Clone)]
pub struct GateSessionState {
    session_id: String,
    taint: TaintTag,
    taint_history: Vec<TaintSource>,
    created_mono_ms: u64,
}

impl GateSessionState {
    pub fn new(session_id: impl Into<String>, created_mono_ms: u64) -> Self {
        Self::new_with_taint(session_id, created_mono_ms, TaintTag::Clean)
    }

    pub fn new_with_taint(
        session_id: impl Into<String>,
        created_mono_ms: u64,
        taint: TaintTag,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            taint,
            taint_history: Vec::new(),
            created_mono_ms,
        }
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub fn taint(&self) -> TaintTag {
        self.taint
    }

    #[must_use]
    pub fn created_mono_ms(&self) -> u64 {
        self.created_mono_ms
    }

    #[must_use]
    pub fn taint_history(&self) -> &[TaintSource] {
        &self.taint_history
    }

    /// Monotonically marks the session `Tainted` upon reading untrusted files, logs, or AT-SPI trees.
    /// There is deliberately no method to downgrade `Tainted -> Clean`.
    pub fn record_untrusted_read(&mut self, source: TaintSource) {
        self.taint = self.taint.join(TaintTag::Tainted);
        if self.taint_history.len() < MAX_TAINT_HISTORY_PER_SESSION {
            self.taint_history.push(source);
        }
    }

    /// Evaluates whether the action tier requires an `approve.sock` HMAC-SHA256 operator token.
    /// `Tier3ExternalSensitive` ALWAYS requires operator approval even on a `Clean` session (`GATE-02`).
    #[must_use]
    pub fn requires_approval(&self, tier: ActionTier) -> bool {
        match tier {
            ActionTier::Tier0ReadTelemetry | ActionTier::Tier1ScratchWrite => false,
            ActionTier::Tier2SystemMutate => self.taint.is_tainted(),
            ActionTier::Tier3ExternalSensitive => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taint_lattice_is_strictly_monotonic_and_tier3_always_requires_approval() {
        let mut s = GateSessionState::new("sess-1", 100);
        assert_eq!(s.taint(), TaintTag::Clean);
        assert!(!s.requires_approval(ActionTier::Tier0ReadTelemetry));
        assert!(!s.requires_approval(ActionTier::Tier1ScratchWrite));
        assert!(!s.requires_approval(ActionTier::Tier2SystemMutate));
        assert!(s.requires_approval(ActionTier::Tier3ExternalSensitive));

        s.record_untrusted_read(TaintSource::AtSpiQuery);
        assert_eq!(s.taint(), TaintTag::Tainted);
        assert!(!s.requires_approval(ActionTier::Tier0ReadTelemetry));
        assert!(!s.requires_approval(ActionTier::Tier1ScratchWrite));
        assert!(s.requires_approval(ActionTier::Tier2SystemMutate));
        assert!(s.requires_approval(ActionTier::Tier3ExternalSensitive));

        s.record_untrusted_read(TaintSource::ExternalFileRead);
        assert_eq!(s.taint(), TaintTag::Tainted);
        assert_eq!(s.taint_history().len(), 2);
    }
}
