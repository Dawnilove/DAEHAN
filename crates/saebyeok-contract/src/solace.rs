// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wire and domain contracts for `SAEBYEOK Solace` (`撫民`) Local AI Desktop Companion
//! (`openspec/changes/v3.2-saebyeok-solace/spec.md` §4.1; `#![forbid(unsafe_code)]`, `0` OS I/O).

use crate::crypto::{sha256, to_hex_lower};
pub use crate::host_profile::MonitorRect;
use crate::sleep_format::BoundedGuiOp;

pub const SOLACE_MAX_MONITORS: usize = 8;
pub const SOLACE_MAX_ELEMENTS: usize = 64;
pub const SOLACE_MAX_PLAN_STEPS: usize = 16;
pub const SOLACE_MAX_BOUNDED_OPS: usize = 64;
pub const SOLACE_MAX_GOAL_BYTES: usize = 4096;
pub const SOLACE_MAX_LABEL_CHARS: usize = 64;
pub const SOLACE_MAX_TYPE_TEXT_CHARS: usize = 512;
pub const SOLACE_MAX_KEY_MODIFIERS: usize = 4;
pub const SOLACE_MAX_SCROLL_DELTA: i16 = 12;
pub const SOLACE_MAX_ACTOR_ID_LEN: usize = 24;
pub const SOLACE_DEFAULT_ACTOR_ID: &str = "primary";
pub const SOLACE_COORD_MAX_PX: i32 = 16_384;
pub const SOLACE_APPROVAL_TTL_MS: u64 = 60_000;
pub const SOLACE_REDACTED_MASK: &str = "••••";

const PLAN_DIGEST_DOMAIN: &[u8] = b"DHSOLACEPLAN01";

/// Operator-selected autonomy mode for `SAEBYEOK Solace`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolaceMode {
    /// Startup default: hard-blocks all OS actuation (`bounded_gui_ops == []`, `desktop_exec_ops == []`).
    GuideOnly = 0,
    /// Digest-bound operator HMAC approval required before releasing actuation ops.
    CoPilot = 1,
    /// Low-risk GUI actuation with `< 10 ms` human preemption; sensitive actions still require approval.
    Autonomous = 2,
}

impl SolaceMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GuideOnly => "GuideOnly",
            Self::CoPilot => "CoPilot",
            Self::Autonomous => "Autonomous",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "guideonly" | "guide_only" | "guide" => Some(Self::GuideOnly),
            "copilot" | "co_pilot" => Some(Self::CoPilot),
            "autonomous" | "boundedauto" | "bounded_auto" => Some(Self::Autonomous),
            _ => None,
        }
    }
}

/// Pointer motion speed profile (1:1 parity with Duktio `PointerMotionPacer.Profile`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolaceMotionProfile {
    Natural = 0,
    Fast = 1,
    Instant = 2,
}

impl SolaceMotionProfile {
    #[must_use]
    pub const fn wire_id(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Fast => "fast",
            Self::Instant => "instant",
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Natural => "Natural",
            Self::Fast => "Fast",
            Self::Instant => "Instant",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "natural" => Some(Self::Natural),
            "fast" => Some(Self::Fast),
            "instant" => Some(Self::Instant),
            _ => None,
        }
    }
}

/// Fail-closed risk classification assigned to every `SolaceActionPlan`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SolaceRiskTier {
    ReadOnly = 0,
    LowGui = 1,
    SensitiveRequiresApproval = 2,
    Blocked = 3,
}

impl SolaceRiskTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "ReadOnly",
            Self::LowGui => "LowGui",
            Self::SensitiveRequiresApproval => "SensitiveRequiresApproval",
            Self::Blocked => "Blocked",
        }
    }
}

/// Finite state machine state of a `SAEBYEOK Solace` desktop companion session.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolaceSessionState {
    Idle = 0,
    Planning = 1,
    Guiding = 2,
    AwaitingApproval = 3,
    Executing = 4,
    Preempted = 5,
    EStop = 6,
    Error = 7,
}

impl SolaceSessionState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Planning => "Planning",
            Self::Guiding => "Guiding",
            Self::AwaitingApproval => "AwaitingApproval",
            Self::Executing => "Executing",
            Self::Preempted => "Preempted",
            Self::EStop => "EStop",
            Self::Error => "Error",
        }
    }
}

/// Sanitized AT-SPI2 Set-of-Mark (`[1]..[64]`) desktop element descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceElementRef {
    pub mark_id: u8,          // 1..=64
    pub app_name: String,
    pub role: String,
    pub label: String,        // Sanitized; "••••" when is_password == true
    pub bounds: [i32; 4],     // [x, y, width, height] in virtual X11 root px
    pub focused: bool,
    pub enabled: bool,
    pub is_password: bool,
    pub tainted: bool,
}

/// Non-actuating click-through overlay visual instruction (`overlay_worker.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceOverlayOp {
    ClearAll,
    ShowMarks {
        marks: Vec<SolaceElementRef>,
    },
    Spotlight {
        mark_id: Option<u8>,
        bounds: [i32; 4],
        caption: String,
        step_ordinal: u8,
    },
    Arrow {
        from_px: [i32; 2],
        to_px: [i32; 2],
        label: Option<String>,
    },
    CursorEvent {
        actor_id: Option<String>, // Validated 1..=24 ASCII [A-Za-z0-9_-], default "primary"
        kind: String,             // "move" | "click" | "typing" | "key" | "read" | "thinking" | "hide"
        coord: Option<[i32; 2]>,
        bounds: Option<[i32; 4]>,
        label: Option<String>,
        password: bool,
    },
}

/// Closed high-level action intent parsed from Solace model `<tool_call>` payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceActionIntent {
    Annotate {
        mark_id: Option<u8>,
        bounds: [i32; 4],
        caption: String,
    },
    ClearOverlay,
    PointerMove {
        x_px: i32,
        y_px: i32,
    },
    Click {
        mark_id: Option<u8>,
        x_px: i32,
        y_px: i32,
        button: u8,
        tap_count: u8,
    },
    Drag {
        start_x_px: i32,
        start_y_px: i32,
        end_x_px: i32,
        end_y_px: i32,
        button: u8,
    },
    KeyTap {
        keycode: u16,
    },
    KeyCombo {
        modifiers: Vec<u16>,
        keycode: u16,
    },
    TypeText {
        mark_id: Option<u8>,
        text_utf8: String,
        password_field: bool,
    },
    Scroll {
        x_px: i32,
        y_px: i32,
        delta_x: i16,
        delta_y: i16,
    },
    ReleaseAll,
    Rollback {
        reason: String,
    },
}

/// Strictly-typed desktop execution sequence lowered from validated [`SolaceActionIntent`]s.
/// Released ONLY after canonical digest (`plan_sha256`) + operator HMAC verification in `CoPilot`
/// or sensitive escalations (or `LowGui` in `Autonomous`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceDesktopExecOp {
    Spinal(BoundedGuiOp),
    Drag {
        start_x_px: u16,
        start_y_px: u16,
        end_x_px: u16,
        end_y_px: u16,
        button: u8,
    },
    KeyCombo {
        modifiers: Vec<u16>,
        keycode: u16,
    },
    TypeText {
        mark_id: Option<u8>,
        text_utf8: String,
        password_field: bool,
    },
    Scroll {
        x_px: u16,
        y_px: u16,
        delta_x: i8,
        delta_y: i8,
    },
}

/// Canonical compiled plan returned by `saebyeok-core::solace` and `/v1/solace/plan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceActionPlan {
    pub plan_id: String,
    pub session_id: String,
    pub mode: SolaceMode,
    pub motion_profile: SolaceMotionProfile,
    pub risk_tier: SolaceRiskTier,
    pub requires_approval: bool,
    pub tainted_context: bool,
    pub assistant_message_ko: String,
    pub intents: Vec<SolaceActionIntent>,
    pub overlay_ops: Vec<SolaceOverlayOp>,
    pub bounded_gui_ops: Vec<BoundedGuiOp>,
    pub desktop_exec_ops: Vec<SolaceDesktopExecOp>,
    pub plan_sha256: [u8; 32],
}

fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_opt_u8(out: &mut Vec<u8>, v: Option<u8>) {
    match v {
        None => out.push(0),
        Some(x) => {
            out.push(1);
            out.push(x);
        }
    }
}

fn encode_bounded_gui_op(out: &mut Vec<u8>, op: &BoundedGuiOp) {
    match *op {
        BoundedGuiOp::PointerMove { x_px, y_px } => {
            out.push(0x01);
            out.extend_from_slice(&x_px.to_le_bytes());
            out.extend_from_slice(&y_px.to_le_bytes());
        }
        BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
            out.push(0x02);
            out.push(button);
            out.extend_from_slice(&x_px.to_le_bytes());
            out.extend_from_slice(&y_px.to_le_bytes());
        }
        BoundedGuiOp::KeyTap { keycode } => {
            out.push(0x03);
            out.extend_from_slice(&keycode.to_le_bytes());
        }
        BoundedGuiOp::ReleaseAll => {
            out.push(0x04);
        }
    }
}

fn encode_intent(out: &mut Vec<u8>, intent: &SolaceActionIntent) {
    match intent {
        SolaceActionIntent::Annotate {
            mark_id,
            bounds,
            caption,
        } => {
            out.push(0x01);
            push_opt_u8(out, *mark_id);
            for b in bounds {
                out.extend_from_slice(&b.to_le_bytes());
            }
            push_len_prefixed(out, caption.as_bytes());
        }
        SolaceActionIntent::ClearOverlay => out.push(0x02),
        SolaceActionIntent::PointerMove { x_px, y_px } => {
            out.push(0x03);
            out.extend_from_slice(&x_px.to_le_bytes());
            out.extend_from_slice(&y_px.to_le_bytes());
        }
        SolaceActionIntent::Click {
            mark_id,
            x_px,
            y_px,
            button,
            tap_count,
        } => {
            out.push(0x04);
            push_opt_u8(out, *mark_id);
            out.extend_from_slice(&x_px.to_le_bytes());
            out.extend_from_slice(&y_px.to_le_bytes());
            out.push(*button);
            out.push(*tap_count);
        }
        SolaceActionIntent::Drag {
            start_x_px,
            start_y_px,
            end_x_px,
            end_y_px,
            button,
        } => {
            out.push(0x05);
            out.extend_from_slice(&start_x_px.to_le_bytes());
            out.extend_from_slice(&start_y_px.to_le_bytes());
            out.extend_from_slice(&end_x_px.to_le_bytes());
            out.extend_from_slice(&end_y_px.to_le_bytes());
            out.push(*button);
        }
        SolaceActionIntent::KeyTap { keycode } => {
            out.push(0x06);
            out.extend_from_slice(&keycode.to_le_bytes());
        }
        SolaceActionIntent::KeyCombo { modifiers, keycode } => {
            out.push(0x07);
            out.extend_from_slice(&(modifiers.len() as u64).to_le_bytes());
            for m in modifiers {
                out.extend_from_slice(&m.to_le_bytes());
            }
            out.extend_from_slice(&keycode.to_le_bytes());
        }
        SolaceActionIntent::TypeText {
            mark_id,
            text_utf8,
            password_field,
        } => {
            out.push(0x08);
            push_opt_u8(out, *mark_id);
            push_len_prefixed(out, text_utf8.as_bytes());
            out.push(u8::from(*password_field));
        }
        SolaceActionIntent::Scroll {
            x_px,
            y_px,
            delta_x,
            delta_y,
        } => {
            out.push(0x09);
            out.extend_from_slice(&x_px.to_le_bytes());
            out.extend_from_slice(&y_px.to_le_bytes());
            out.extend_from_slice(&delta_x.to_le_bytes());
            out.extend_from_slice(&delta_y.to_le_bytes());
        }
        SolaceActionIntent::ReleaseAll => out.push(0x0A),
        SolaceActionIntent::Rollback { reason } => {
            out.push(0x0B);
            push_len_prefixed(out, reason.as_bytes());
        }
    }
}

fn encode_desktop_exec_op(out: &mut Vec<u8>, op: &SolaceDesktopExecOp) {
    match op {
        SolaceDesktopExecOp::Spinal(g) => {
            out.push(0x01);
            encode_bounded_gui_op(out, g);
        }
        SolaceDesktopExecOp::Drag {
            start_x_px,
            start_y_px,
            end_x_px,
            end_y_px,
            button,
        } => {
            out.push(0x02);
            out.extend_from_slice(&start_x_px.to_le_bytes());
            out.extend_from_slice(&start_y_px.to_le_bytes());
            out.extend_from_slice(&end_x_px.to_le_bytes());
            out.extend_from_slice(&end_y_px.to_le_bytes());
            out.push(*button);
        }
        SolaceDesktopExecOp::KeyCombo { modifiers, keycode } => {
            out.push(0x03);
            out.extend_from_slice(&(modifiers.len() as u64).to_le_bytes());
            for m in modifiers {
                out.extend_from_slice(&m.to_le_bytes());
            }
            out.extend_from_slice(&keycode.to_le_bytes());
        }
        SolaceDesktopExecOp::TypeText {
            mark_id,
            text_utf8,
            password_field,
        } => {
            out.push(0x04);
            push_opt_u8(out, *mark_id);
            push_len_prefixed(out, text_utf8.as_bytes());
            out.push(u8::from(*password_field));
        }
        SolaceDesktopExecOp::Scroll {
            x_px,
            y_px,
            delta_x,
            delta_y,
        } => {
            out.push(0x05);
            out.extend_from_slice(&x_px.to_le_bytes());
            out.extend_from_slice(&y_px.to_le_bytes());
            out.push(*delta_x as u8);
            out.push(*delta_y as u8);
        }
    }
}

impl SolaceActionPlan {
    /// Unambiguous canonical byte encoding over
    /// `session_id + mode + motion_profile + tainted_context + intents + bounded_gui_ops + desktop_exec_ops`.
    #[must_use]
    pub fn canonical_action_bytes_with_context(
        session_id: &str,
        mode: SolaceMode,
        motion_profile: SolaceMotionProfile,
        tainted_context: bool,
        intents: &[SolaceActionIntent],
        bounded_gui_ops: &[BoundedGuiOp],
        desktop_exec_ops: &[SolaceDesktopExecOp],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(132 + session_id.len());
        out.extend_from_slice(PLAN_DIGEST_DOMAIN);
        push_len_prefixed(&mut out, session_id.as_bytes());
        out.push(mode as u8);
        out.push(motion_profile as u8);
        out.push(u8::from(tainted_context));

        out.extend_from_slice(&(intents.len() as u64).to_le_bytes());
        for intent in intents {
            encode_intent(&mut out, intent);
        }

        out.extend_from_slice(&(bounded_gui_ops.len() as u64).to_le_bytes());
        for op in bounded_gui_ops {
            encode_bounded_gui_op(&mut out, op);
        }

        out.extend_from_slice(&(desktop_exec_ops.len() as u64).to_le_bytes());
        for op in desktop_exec_ops {
            encode_desktop_exec_op(&mut out, op);
        }
        out
    }

    /// Canonical SHA-256 (`action_digest`) binding `PendingApproval` to the exact compiled plan
    /// including `motion_profile` and `tainted_context`.
    #[must_use]
    pub fn compute_plan_sha256_with_context(
        session_id: &str,
        mode: SolaceMode,
        motion_profile: SolaceMotionProfile,
        tainted_context: bool,
        intents: &[SolaceActionIntent],
        bounded_gui_ops: &[BoundedGuiOp],
        desktop_exec_ops: &[SolaceDesktopExecOp],
    ) -> [u8; 32] {
        let bytes = Self::canonical_action_bytes_with_context(
            session_id,
            mode,
            motion_profile,
            tainted_context,
            intents,
            bounded_gui_ops,
            desktop_exec_ops,
        );
        sha256(&bytes)
    }

    /// Backward-compatible canonical byte helper defaulting to `(SolaceMotionProfile::Natural, false)`.
    #[must_use]
    pub fn canonical_action_bytes(
        session_id: &str,
        mode: SolaceMode,
        intents: &[SolaceActionIntent],
        bounded_gui_ops: &[BoundedGuiOp],
        desktop_exec_ops: &[SolaceDesktopExecOp],
    ) -> Vec<u8> {
        Self::canonical_action_bytes_with_context(
            session_id,
            mode,
            SolaceMotionProfile::Natural,
            false,
            intents,
            bounded_gui_ops,
            desktop_exec_ops,
        )
    }

    /// Backward-compatible canonical SHA-256 helper defaulting to `(SolaceMotionProfile::Natural, false)`.
    #[must_use]
    pub fn compute_plan_sha256(
        session_id: &str,
        mode: SolaceMode,
        intents: &[SolaceActionIntent],
        bounded_gui_ops: &[BoundedGuiOp],
        desktop_exec_ops: &[SolaceDesktopExecOp],
    ) -> [u8; 32] {
        Self::compute_plan_sha256_with_context(
            session_id,
            mode,
            SolaceMotionProfile::Natural,
            false,
            intents,
            bounded_gui_ops,
            desktop_exec_ops,
        )
    }

    /// Lowercase 64-char hex digest of `self.plan_sha256`.
    #[must_use]
    pub fn action_digest_hex(&self) -> String {
        to_hex_lower(&self.plan_sha256)
    }
}

/// Request payload for `POST /v1/solace/plan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolacePlanRequest {
    pub session_id: String,
    pub goal: String,
    pub mode: SolaceMode,
    pub motion_profile: SolaceMotionProfile,
    pub monitors: Vec<MonitorRect>,
    pub elements: Vec<SolaceElementRef>,
    pub solace_window_bounds: Option<[i32; 4]>,
}

/// Response payload for `POST /v1/solace/plan`.
#[derive(Debug, Clone, PartialEq)]
pub struct SolacePlanResponse {
    pub state: SolaceSessionState,
    pub plan: SolaceActionPlan,
    pub approval_nonce_hex: Option<String>,
    pub approval_session_id: Option<String>,
    pub action_digest_hex: Option<String>,
    pub approval_expires_unix_ms: Option<u64>,
    pub model_id: String,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
}

/// Request payload for `POST /v1/solace/approve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceApproveRequest {
    pub session_id: String,
    pub nonce_hex: String,
    pub action_digest_hex: String,
    pub provided_hmac_hex: String,
}

/// Response payload for `POST /v1/solace/approve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceApproveResponse {
    pub state: SolaceSessionState,
    pub plan_id: String,
    pub action_digest_hex: String,
    pub bounded_gui_ops: Vec<BoundedGuiOp>,
    pub desktop_exec_ops: Vec<SolaceDesktopExecOp>,
    pub overlay_ops: Vec<SolaceOverlayOp>,
}

/// Response payload for `POST /v1/solace/cancel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceCancelResponse {
    pub state: SolaceSessionState,
    pub release_all: bool,
    pub release_ops: Vec<BoundedGuiOp>,
    pub overlay_ops: Vec<SolaceOverlayOp>,
}

/// Response payload for `GET /v1/solace/status`.
#[derive(Debug, Clone, PartialEq)]
pub struct SolaceStatusResponse {
    pub state: SolaceSessionState,
    pub mode: SolaceMode,
    pub motion_profile: SolaceMotionProfile,
    pub effective_motion_profile: SolaceMotionProfile,
    pub human_yield_remaining_ms: u64,
    pub model_id: String,
    pub backend_kind: String,
    pub vram_free_pct: f64,
    pub has_pending_approval: bool,
}

/// Response payload for `POST /v1/solace/rollback`.
#[derive(Debug, Clone, PartialEq)]
pub struct SolaceRollbackResponse {
    pub rolled_back: bool,
    pub state: SolaceSessionState,
    pub elapsed_ms: f64,
    pub release_ops: Vec<BoundedGuiOp>,
}

/// Validate `actor_id` for [`SolaceOverlayOp::CursorEvent`] (`1..=24` ASCII `[A-Za-z0-9_-]`; `None` -> `"primary"`).
pub fn validate_solace_actor_id(actor_id: Option<&str>) -> Result<String, &'static str> {
    let Some(raw) = actor_id else {
        return Ok(SOLACE_DEFAULT_ACTOR_ID.to_owned());
    };
    if raw.is_empty() || raw.len() > SOLACE_MAX_ACTOR_ID_LEN {
        return Err("actor_id length must be in 1..=24");
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("actor_id must contain only ASCII [A-Za-z0-9_-]");
    }
    Ok(raw.to_owned())
}

/// Decode a 32-char hex string into 16 raw bytes.
#[must_use]
pub fn parse_hex_16(hex: &str) -> Option<[u8; 16]> {
    let bytes = hex.trim().as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Some(out)
}

/// Decode a 64-char hex string into 32 raw bytes.
#[must_use]
pub fn parse_hex_32(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.trim().as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[idx] = (hi << 4) | lo;
    }
    Some(out)
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PendingApproval;

    #[test]
    fn monitor_rect_saebyeok_4070s_dual_geometry_and_dead_zone() {
        let mons = MonitorRect::saebyeok_4070s_dual();
        assert_eq!(mons[0].name, "DP-4");
        assert_eq!(mons[1].name, "HDMI-0");
        assert!(!mons[0].is_primary);
        assert!(mons[1].is_primary);

        // Inside DP-4 portrait
        assert!(mons[0].contains_px(0, 0));
        assert!(mons[0].contains_px(1079, 1919));
        assert!(!mons[0].contains_px(1080, 0));

        // Inside HDMI-0 primary landscape
        assert!(mons[1].contains_px(1080, 0));
        assert!(mons[1].contains_px(2999, 1079));
        assert!(!mons[1].contains_px(3000, 1079));

        // Asymmetric dead zone below HDMI-0: (1080..3000, 1080..1920)
        assert!(!mons[0].contains_px(1500, 1500));
        assert!(!mons[1].contains_px(1500, 1500));

        // Clamp on HDMI-0
        assert_eq!(mons[1].clamp_px(1500, 1500), (1500, 1079));
    }

    #[test]
    fn canonical_plan_sha256_is_deterministic_and_tamper_sensitive() {
        let intents = vec![SolaceActionIntent::Click {
            mark_id: Some(1),
            x_px: 1500,
            y_px: 500,
            button: 1,
            tap_count: 1,
        }];
        let spinal = vec![BoundedGuiOp::ButtonClick {
            button: 1,
            x_px: 1500,
            y_px: 500,
        }];
        let exec = vec![SolaceDesktopExecOp::Spinal(spinal[0])];

        let h1 = SolaceActionPlan::compute_plan_sha256(
            "sess-a",
            SolaceMode::CoPilot,
            &intents,
            &spinal,
            &exec,
        );
        let h2 = SolaceActionPlan::compute_plan_sha256(
            "sess-a",
            SolaceMode::CoPilot,
            &intents,
            &spinal,
            &exec,
        );
        assert_eq!(h1, h2);

        // Mutating session_id, mode, or coordinate changes digest
        let h_sess = SolaceActionPlan::compute_plan_sha256(
            "sess-b",
            SolaceMode::CoPilot,
            &intents,
            &spinal,
            &exec,
        );
        assert_ne!(h1, h_sess);

        let h_mode = SolaceActionPlan::compute_plan_sha256(
            "sess-a",
            SolaceMode::Autonomous,
            &intents,
            &spinal,
            &exec,
        );
        assert_ne!(h1, h_mode);

        let h_profile = SolaceActionPlan::compute_plan_sha256_with_context(
            "sess-a",
            SolaceMode::CoPilot,
            SolaceMotionProfile::Fast,
            false,
            &intents,
            &spinal,
            &exec,
        );
        assert_ne!(h1, h_profile);

        let h_tainted = SolaceActionPlan::compute_plan_sha256_with_context(
            "sess-a",
            SolaceMode::CoPilot,
            SolaceMotionProfile::Natural,
            true,
            &intents,
            &spinal,
            &exec,
        );
        assert_ne!(h1, h_tainted);

        let mut approval = PendingApproval {
            session_id: "sess-a".to_owned(),
            challenge_nonce: [0xA5u8; 16],
            action_sha256: h1,
            expires_mono_ms: 100_000,
            consumed: false,
        };
        let key = [0x42u8; 32];
        let mac = approval.compute_hmac(&key);
        assert!(approval.verify_and_consume(&key, &mac, 99_999, &h1));
        assert!(!approval.verify_and_consume(&key, &mac, 99_999, &h1));
    }

    #[test]
    fn actor_id_validation_enforces_ascii_1_to_24() {
        assert_eq!(validate_solace_actor_id(None).unwrap(), "primary");
        assert_eq!(validate_solace_actor_id(Some("agent_01-a")).unwrap(), "agent_01-a");
        assert!(validate_solace_actor_id(Some("")).is_err());
        assert!(validate_solace_actor_id(Some(&"a".repeat(25))).is_err());
        assert!(validate_solace_actor_id(Some("bad space")).is_err());
        assert!(validate_solace_actor_id(Some("한글")).is_err());
        assert!(validate_solace_actor_id(Some("x\ny")).is_err());
    }

    #[test]
    fn hex_decoders_roundtrip_and_reject_invalid() {
        let b16 = [0x12u8, 0x34, 0xAB, 0xCD, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0xFE, 0x00];
        let h16 = to_hex_lower(&b16);
        assert_eq!(parse_hex_16(&h16), Some(b16));
        assert_eq!(parse_hex_16("1234"), None);
        assert_eq!(parse_hex_16(&"zz".repeat(16)), None);

        let b32 = [0x7Fu8; 32];
        let h32 = to_hex_lower(&b32);
        assert_eq!(parse_hex_32(&h32), Some(b32));
        assert_eq!(parse_hex_32(&h16), None);
    }
}
