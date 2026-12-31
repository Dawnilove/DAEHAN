// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-monitor union coordinate validation, Liang-Barsky drag-segment self-window intersection,
//! fast-path + fence-safe AT-SPI2 sanitizer, and Set-of-Mark `[1..64]` ranker.

use core::fmt;

use saebyeok_contract::{
    validate_solace_actor_id, MonitorRect, SolaceElementRef, SOLACE_COORD_MAX_PX,
    SOLACE_MAX_ELEMENTS, SOLACE_MAX_LABEL_CHARS, SOLACE_MAX_SCROLL_DELTA, SOLACE_REDACTED_MASK,
};

/// Allowed Linux `<linux/input-event-codes.h>` modifier keycodes for `KeyCombo`.
pub const ALLOWED_MODIFIER_KEYCODES: [u16; 8] = [29, 97, 42, 54, 56, 100, 125, 126];

/// Validation error returned by Solace grounding, tool parsing, and actor validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceValidationError {
    InvalidActorId(&'static str),
    UnclosedToolCall,
    UnknownTool(String),
    InvalidToolArguments(String),
    TooManyPlanSteps { count: usize, max: usize },
}

impl fmt::Display for SolaceValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidActorId(msg) => write!(f, "invalid Solace actor_id: {msg}"),
            Self::UnclosedToolCall => {
                write!(f, "unclosed or nested <tool_call> block rejected fail-closed")
            }
            Self::UnknownTool(name) => {
                write!(f, "unknown Solace tool '{name}' rejected fail-closed")
            }
            Self::InvalidToolArguments(msg) => {
                write!(f, "invalid Solace tool arguments: {msg}")
            }
            Self::TooManyPlanSteps { count, max } => {
                write!(f, "Solace plan has {count} steps exceeding ceiling {max}")
            }
        }
    }
}

impl std::error::Error for SolaceValidationError {}

/// Lowering error returned by `lower_to_bounded_gui_ops` and `lower_to_desktop_client_ops`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceLoweringError {
    CoordinateOutOfRange { x_px: i32, y_px: i32 },
    InvalidButton(u8),
    InvalidTapCount(u8),
    ForbiddenKeycode(u16),
    ForbiddenKeyCombo(String),
    TextTooLong { chars: usize, max: usize },
    ScrollDeltaOutOfRange { delta_x: i16, delta_y: i16 },
    OpCeilingExceeded { count: usize, max: usize },
}

impl fmt::Display for SolaceLoweringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinateOutOfRange { x_px, y_px } => {
                write!(
                    f,
                    "coordinate ({x_px}, {y_px}) out of valid range 0..={SOLACE_COORD_MAX_PX}"
                )
            }
            Self::InvalidButton(b) => write!(f, "invalid mouse button {b} (expected 1..=3)"),
            Self::InvalidTapCount(t) => write!(f, "invalid tap_count {t} (expected 1..=3)"),
            Self::ForbiddenKeycode(kc) => write!(f, "forbidden or out-of-range keycode {kc}"),
            Self::ForbiddenKeyCombo(msg) => write!(f, "forbidden key combo: {msg}"),
            Self::TextTooLong { chars, max } => {
                write!(f, "TypeText length {chars} exceeds ceiling {max} UTF-8 chars")
            }
            Self::ScrollDeltaOutOfRange { delta_x, delta_y } => write!(
                f,
                "scroll delta ({delta_x}, {delta_y}) exceeds |delta| <= {SOLACE_MAX_SCROLL_DELTA}"
            ),
            Self::OpCeilingExceeded { count, max } => {
                write!(f, "lowered op count {count} exceeds ceiling {max}")
            }
        }
    }
}

impl std::error::Error for SolaceLoweringError {}

/// Approval verification error returned by `SolaceSessionFsm::approve`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolaceApprovalError {
    NoPendingApproval,
    MalformedHex(&'static str),
    SessionOrNonceMismatch,
    Expired,
    AlreadyConsumed,
    InvalidHmacOrDigest,
}

impl fmt::Display for SolaceApprovalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPendingApproval => write!(f, "no active Solace approval challenge"),
            Self::MalformedHex(field) => write!(f, "malformed hex in approval field '{field}'"),
            Self::SessionOrNonceMismatch => {
                write!(f, "approval session_id or challenge nonce mismatch")
            }
            Self::Expired => write!(f, "approval challenge has expired"),
            Self::AlreadyConsumed => {
                write!(f, "approval challenge was already consumed (replay blocked)")
            }
            Self::InvalidHmacOrDigest => {
                write!(f, "invalid operator HMAC or action digest mismatch")
            }
        }
    }
}

impl std::error::Error for SolaceApprovalError {}

/// Strict actuation coordinate validation against the exact union of active [`MonitorRect`]s.
#[must_use]
pub fn point_in_monitor_union(monitors: &[MonitorRect], x_px: i32, y_px: i32) -> bool {
    if monitors.is_empty()
        || x_px < 0
        || x_px > SOLACE_COORD_MAX_PX
        || y_px < 0
        || y_px > SOLACE_COORD_MAX_PX
    {
        return false;
    }
    monitors.iter().any(|m| m.contains_px(x_px, y_px))
}

/// Nearest-monitor interior projection strictly for non-actuating overlay annotations.
#[must_use]
pub fn clamp_to_monitor_union(
    monitors: &[MonitorRect],
    x_px: i32,
    y_px: i32,
) -> Option<(u16, u16, usize)> {
    if monitors.is_empty()
        || x_px < 0
        || x_px > SOLACE_COORD_MAX_PX
        || y_px < 0
        || y_px > SOLACE_COORD_MAX_PX
    {
        return None;
    }
    let mut best: Option<(i128, u16, u16, usize)> = None;
    for (idx, m) in monitors.iter().enumerate() {
        if m.width == 0 || m.height == 0 {
            continue;
        }
        let (cx, cy) = m.clamp_px(x_px, y_px);
        if cx < 0 || cx > SOLACE_COORD_MAX_PX || cy < 0 || cy > SOLACE_COORD_MAX_PX {
            continue;
        }
        let dx = i128::from(cx) - i128::from(x_px);
        let dy = i128::from(cy) - i128::from(y_px);
        let d2 = dx * dx + dy * dy;
        let better = match best {
            None => true,
            Some((bd2, _, _, _)) => d2 < bd2,
        };
        if better {
            best = Some((d2, cx as u16, cy as u16, idx));
        }
    }
    best.map(|(_, cx, cy, idx)| (cx, cy, idx))
}

/// True iff `(x_px, y_px)` lies inside `[rx, rx + rw) x [ry, ry + rh)`.
#[must_use]
pub const fn point_in_rect(rect: [i32; 4], x_px: i32, y_px: i32) -> bool {
    let [rx, ry, rw, rh] = rect;
    if rw <= 0 || rh <= 0 {
        return false;
    }
    let x0 = rx as i64;
    let y0 = ry as i64;
    let x1 = x0 + (rw as i64);
    let y1 = y0 + (rh as i64);
    let px = x_px as i64;
    let py = y_px as i64;
    px >= x0 && px < x1 && py >= y0 && py < y1
}

/// Liang-Barsky line-segment vs pixel-rectangle `[rx, rx + rw) x [ry, ry + rh)` intersection test.
///
/// Returns `true` even when both `(x0, y0)` and `(x1, y1)` lie strictly outside `rect` if the
/// straight drag trajectory passes through any pixel of `rect` (`[P1-BUG-10]`).
#[must_use]
pub fn segment_intersects_rect(
    rect: [i32; 4],
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
) -> bool {
    let [rx, ry, rw, rh] = rect;
    if rw <= 0 || rh <= 0 {
        return false;
    }
    if point_in_rect(rect, x0, y0) || point_in_rect(rect, x1, y1) {
        return true;
    }
    let xmin = f64::from(rx);
    let xmax = (i64::from(rx) + i64::from(rw) - 1) as f64;
    let ymin = f64::from(ry);
    let ymax = (i64::from(ry) + i64::from(rh) - 1) as f64;

    let p0x = f64::from(x0);
    let p0y = f64::from(y0);
    let dx = f64::from(x1) - p0x;
    let dy = f64::from(y1) - p0y;

    let mut t_enter = 0.0f64;
    let mut t_leave = 1.0f64;
    let edges = [
        (-dx, p0x - xmin),
        (dx, xmax - p0x),
        (-dy, p0y - ymin),
        (dy, ymax - p0y),
    ];
    for (p, q) in edges {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                if t > t_leave {
                    return false;
                }
                if t > t_enter {
                    t_enter = t;
                }
            } else {
                if t < t_enter {
                    return false;
                }
                if t < t_leave {
                    t_leave = t;
                }
            }
        }
    }
    t_enter <= t_leave
}

/// Validate `actor_id` (`1..=24` ASCII `[A-Za-z0-9_-]`, `None` -> `"primary"`).
pub fn validate_actor_id(actor_id: Option<&str>) -> Result<String, SolaceValidationError> {
    validate_solace_actor_id(actor_id).map_err(SolaceValidationError::InvalidActorId)
}

const EXPLICIT_DELIMITER_TOKENS: &[&str] = &[
    "<untrusted_screen_state>",
    "</untrusted_screen_state>",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "</|tool_call|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<system>",
    "</system>",
    "<user>",
    "</user>",
    "<assistant>",
    "</assistant>",
    "<think>",
    "</think>",
];

#[inline]
fn is_bidi_or_control(ch: char) -> bool {
    let cp = ch as u32;
    (cp < 0x20 && cp != 0x20)
        || cp == 0x7F
        || (0x0080..=0x009F).contains(&cp)
        || (0x202A..=0x202E).contains(&cp)
        || (0x2066..=0x2069).contains(&cp)
        || cp == 0x200E
        || cp == 0x200F
        || cp == 0x061C
}

/// Strip ALL ASCII/C1 controls, Unicode Bidi overrides, fence/ChatML/role/tool tags, and raw
/// `<`/`>` delimiters so untrusted AT-SPI2 strings can NEVER escape `<untrusted_screen_state>`.
#[must_use]
pub fn sanitize_atspi_text(raw: &str, max_chars: usize) -> (String, bool) {
    // Fast path for clean tag-free, control-free text (`0` unnecessary lowercase/tag passes).
    if !raw.bytes().any(|b| b < 0x20 || b == 0x7F || b == b'<' || b == b'>')
        && !raw.chars().any(is_bidi_or_control)
    {
        let mut out = String::with_capacity(raw.len().min(max_chars.saturating_mul(4)));
        let mut prev_space = false;
        let mut char_count = 0usize;
        for ch in raw.trim().chars() {
            if ch == ' ' {
                if !prev_space && !out.is_empty() {
                    if char_count >= max_chars {
                        break;
                    }
                    out.push(' ');
                    char_count += 1;
                    prev_space = true;
                }
                continue;
            }
            if char_count >= max_chars {
                break;
            }
            out.push(ch);
            char_count += 1;
            prev_space = false;
        }
        return (out.trim_end().to_owned(), false);
    }

    let mut injection_detected = false;
    let mut work = raw.to_owned();
    loop {
        let lower = work.to_ascii_lowercase();
        let mut found: Option<(usize, usize)> = None;
        for &tok in EXPLICIT_DELIMITER_TOKENS {
            if let Some(pos) = lower.find(tok) {
                let replace = match found {
                    None => true,
                    Some((best_pos, _)) => pos < best_pos,
                };
                if replace {
                    found = Some((pos, tok.len()));
                }
            }
        }
        let Some((pos, len)) = found else {
            break;
        };
        injection_detected = true;
        work.replace_range(pos..pos + len, " ");
    }

    let mut cleaned = String::with_capacity(work.len());
    let mut chars = work.chars().peekable();
    let mut prev_space = false;

    while let Some(ch) = chars.next() {
        if ch == '<' {
            injection_detected = true;
            let mut look = chars.clone();
            let mut found_close = false;
            let mut span = 0usize;
            for next_c in look.by_ref() {
                span += 1;
                if next_c == '>' {
                    found_close = true;
                    break;
                }
                if next_c == '<' || span > 64 {
                    break;
                }
            }
            if found_close {
                for _ in 0..span {
                    let _ = chars.next();
                }
            }
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch == '>' {
            injection_detected = true;
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        if is_bidi_or_control(ch) {
            injection_detected = true;
            if matches!(ch, '\n' | '\r' | '\t') && !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch == ' ' {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        cleaned.push(ch);
        prev_space = false;
    }

    let trimmed = cleaned.trim();
    let capped: String = trimmed.chars().take(max_chars).collect();
    (capped.trim().to_owned(), injection_detected)
}

#[must_use]
pub fn is_untrusted_content_app(app_name: &str) -> bool {
    let lc = app_name.to_ascii_lowercase();
    const UNTRUSTED: &[&str] = &[
        "firefox",
        "chromium",
        "chrome",
        "brave",
        "epiphany",
        "edge",
        "vivaldi",
        "opera",
        "thunderbird",
        "geary",
        "evolution",
        "slack",
        "discord",
        "telegram",
        "element",
        "signal",
        "teams",
        "kakao",
        "evince",
        "okular",
        "libreoffice",
    ];
    UNTRUSTED.iter().any(|k| lc.contains(k))
}

#[must_use]
pub fn is_terminal_or_auth_app(app_name: &str, role: &str) -> bool {
    let app_lc = app_name.to_ascii_lowercase();
    let role_lc = role.to_ascii_lowercase();
    const SENSITIVE_APPS: &[&str] = &[
        "gnome-terminal",
        "kgx",
        "xterm",
        "alacritty",
        "kitty",
        "wezterm",
        "konsole",
        "tilix",
        "terminator",
        "urxvt",
        "foot",
        "polkit",
        "gcr-prompter",
        "ssh-askpass",
        "pinentry",
        "sudo",
        "pkexec",
    ];
    SENSITIVE_APPS.iter().any(|k| app_lc.contains(k))
        || role_lc.contains("password")
        || app_lc.contains("auth")
}

/// True iff `app_name` matches Solace's own application ID (`saebyeok` or legacy `daehan` variants),
/// preventing self-click / self-approval escalation (`[P0-BUG-01]`).
#[must_use]
pub fn is_self_solace_app(app_name: &str) -> bool {
    let lc = app_name.to_ascii_lowercase();
    const SELF_IDS: &[&str] = &[
        "org.saebyeok.solace",
        "org.blackbuddle.saebyeok.solace",
        "saebyeok-solace",
        "saebyeok_solace",
        "saebyeok solace",
        "org.daehan.solace",
        "org.blackbuddle.daehan.solace",
        "daehan-solace",
        "daehan_solace",
        "daehan solace",
    ];
    SELF_IDS.iter().any(|id| lc.contains(id))
}

fn interactive_role_score(role_lc: &str) -> i32 {
    match role_lc {
        "push button" | "button" | "toggle button" | "menu item" | "link" => 40,
        "text" | "entry" | "password text" | "combo box" | "spin button" => 35,
        "check box" | "radio button" | "switch" | "slider" => 32,
        "page tab" | "tab" | "list item" | "tree item" | "icon" => 24,
        _ if role_lc.contains("button")
            || role_lc.contains("item")
            || role_lc.contains("entry")
            || role_lc.contains("text")
            || role_lc.contains("link") =>
        {
            20
        }
        _ => 5,
    }
}

/// Filter, sanitize, score, and assign deterministic Set-of-Mark IDs `1..=N` (`N <= 64`).
#[must_use]
pub fn rank_set_of_mark_elements(
    raw: &[SolaceElementRef],
    monitors: &[MonitorRect],
    solace_window_bounds: Option<[i32; 4]>,
    goal: &str,
) -> Vec<SolaceElementRef> {
    let goal_tokens: Vec<String> = goal
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|t| t.chars().count() >= 2)
        .collect();

    let mut scored: Vec<(i32, usize, SolaceElementRef)> = Vec::new();

    for (orig_idx, el) in raw.iter().enumerate() {
        if is_self_solace_app(&el.app_name) {
            continue;
        }
        let [bx, by, bw, bh] = el.bounds;
        if bw <= 0 || bh <= 0 {
            continue;
        }
        let cx = bx.saturating_add(bw / 2);
        let cy = by.saturating_add(bh / 2);
        if !point_in_monitor_union(monitors, cx, cy) {
            continue;
        }
        if let Some(sw) = solace_window_bounds {
            if point_in_rect(sw, cx, cy) {
                continue;
            }
        }

        let (clean_app, app_inj) = sanitize_atspi_text(&el.app_name, SOLACE_MAX_LABEL_CHARS);
        if is_self_solace_app(&clean_app) {
            continue;
        }
        let (clean_role, role_inj) = sanitize_atspi_text(&el.role, 32);
        let role_lc = clean_role.to_ascii_lowercase();
        let is_password = el.is_password || role_lc.contains("password");

        let (clean_label, label_inj) = if is_password {
            (SOLACE_REDACTED_MASK.to_owned(), false)
        } else {
            sanitize_atspi_text(&el.label, SOLACE_MAX_LABEL_CHARS)
        };

        let tainted = el.tainted
            || app_inj
            || role_inj
            || label_inj
            || is_untrusted_content_app(&clean_app);

        let mut score = interactive_role_score(&role_lc);
        if el.focused {
            score += 25;
        }
        if el.enabled {
            score += 10;
        }
        if !clean_label.is_empty() {
            score += 8;
        }
        let hay = format!(
            "{} {}",
            clean_label.to_lowercase(),
            clean_app.to_lowercase()
        );
        for tok in &goal_tokens {
            if hay.contains(tok.as_str()) {
                score += 30;
            }
        }

        scored.push((
            score,
            orig_idx,
            SolaceElementRef {
                mark_id: 0,
                app_name: clean_app,
                role: clean_role,
                label: clean_label,
                bounds: el.bounds,
                focused: el.focused,
                enabled: el.enabled,
                is_password,
                tainted,
            },
        ));
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(SOLACE_MAX_ELEMENTS);

    scored
        .into_iter()
        .enumerate()
        .map(|(i, (_, _, mut el))| {
            el.mark_id = (i + 1) as u8;
            el
        })
        .collect()
}
