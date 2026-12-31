// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Fail-closed risk classifier, dual strictly-typed lowering (`BoundedGuiOp` + `SolaceDesktopExecOp`),
//! full-context `tainted_context` evaluation (`[P0-BUG-02]`), Liang-Barsky drag self-window guard
//! (`[P1-BUG-10]`), and context-bound `plan_sha256` compilation.

use saebyeok_contract::{
    BoundedGuiOp, MonitorRect, SolaceActionIntent, SolaceActionPlan, SolaceDesktopExecOp,
    SolaceElementRef, SolaceMode, SolaceOverlayOp, SolacePlanRequest, SolaceRiskTier,
    SOLACE_COORD_MAX_PX, SOLACE_MAX_BOUNDED_OPS, SOLACE_MAX_KEY_MODIFIERS, SOLACE_MAX_SCROLL_DELTA,
    SOLACE_MAX_TYPE_TEXT_CHARS,
};

use super::geometry_sanitize::{
    clamp_to_monitor_union, is_self_solace_app, is_terminal_or_auth_app, is_untrusted_content_app,
    point_in_monitor_union, point_in_rect, segment_intersects_rect, SolaceLoweringError,
    ALLOWED_MODIFIER_KEYCODES,
};
use super::prompt_tools::find_element_by_mark;

#[must_use]
pub const fn is_valid_solace_keycode(keycode: u16) -> bool {
    keycode >= 1
        && keycode <= 248
        && keycode != 99
        && keycode != 116
        && keycode != 142
        && keycode != 143
        && keycode != 152
        && keycode != 205
        && keycode != 238
        && keycode != 247
}

#[must_use]
pub fn is_valid_modifier_keycode(kc: u16) -> bool {
    ALLOWED_MODIFIER_KEYCODES.contains(&kc)
}

fn validate_key_combo(modifiers: &[u16], keycode: u16) -> Result<(), SolaceLoweringError> {
    if !is_valid_solace_keycode(keycode) {
        return Err(SolaceLoweringError::ForbiddenKeycode(keycode));
    }
    if modifiers.is_empty() || modifiers.len() > SOLACE_MAX_KEY_MODIFIERS {
        return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
            "modifiers len {} outside 1..={SOLACE_MAX_KEY_MODIFIERS}",
            modifiers.len()
        )));
    }
    for &m in modifiers {
        if !is_valid_modifier_keycode(m) {
            return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
                "unapproved modifier keycode {m}"
            )));
        }
    }
    let has_ctrl = modifiers.contains(&29) || modifiers.contains(&97);
    let has_alt = modifiers.contains(&56) || modifiers.contains(&100);
    let is_fn_key = (59..=68).contains(&keycode) || keycode == 87 || keycode == 88;
    if has_ctrl && has_alt && (is_fn_key || keycode == 111 || keycode == 14) {
        return Err(SolaceLoweringError::ForbiddenKeyCombo(format!(
            "forbidden VT/system Ctrl+Alt combo with keycode {keycode}"
        )));
    }
    Ok(())
}

fn check_coord_u16(x_px: i32, y_px: i32) -> Result<(u16, u16), SolaceLoweringError> {
    if x_px < 0 || x_px > SOLACE_COORD_MAX_PX || y_px < 0 || y_px > SOLACE_COORD_MAX_PX {
        return Err(SolaceLoweringError::CoordinateOutOfRange { x_px, y_px });
    }
    Ok((x_px as u16, y_px as u16))
}

/// Lower strictly the `saebyeok-gate` spinal subset (`PointerMove`, `Click`, `KeyTap`, `ReleaseAll`).
pub fn lower_to_bounded_gui_ops(
    intents: &[SolaceActionIntent],
) -> Result<Vec<BoundedGuiOp>, SolaceLoweringError> {
    let mut out = Vec::new();
    for intent in intents {
        match intent {
            SolaceActionIntent::PointerMove { x_px, y_px } => {
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                let op = BoundedGuiOp::PointerMove { x_px: x, y_px: y };
                debug_assert!(op.is_valid());
                out.push(op);
            }
            SolaceActionIntent::Click {
                x_px,
                y_px,
                button,
                tap_count,
                ..
            } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if !(*tap_count >= 1 && *tap_count <= 3) {
                    return Err(SolaceLoweringError::InvalidTapCount(*tap_count));
                }
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                for _ in 0..*tap_count {
                    let op = BoundedGuiOp::ButtonClick {
                        button: *button,
                        x_px: x,
                        y_px: y,
                    };
                    debug_assert!(op.is_valid());
                    out.push(op);
                }
            }
            SolaceActionIntent::KeyTap { keycode } => {
                if !is_valid_solace_keycode(*keycode) {
                    return Err(SolaceLoweringError::ForbiddenKeycode(*keycode));
                }
                let op = BoundedGuiOp::KeyTap { keycode: *keycode };
                debug_assert!(op.is_valid());
                out.push(op);
            }
            SolaceActionIntent::ReleaseAll => {
                out.push(BoundedGuiOp::ReleaseAll);
            }
            SolaceActionIntent::Annotate { .. }
            | SolaceActionIntent::ClearOverlay
            | SolaceActionIntent::Drag { .. }
            | SolaceActionIntent::KeyCombo { .. }
            | SolaceActionIntent::TypeText { .. }
            | SolaceActionIntent::Scroll { .. }
            | SolaceActionIntent::Rollback { .. } => {}
        }
        if out.len() > SOLACE_MAX_BOUNDED_OPS {
            return Err(SolaceLoweringError::OpCeilingExceeded {
                count: out.len(),
                max: SOLACE_MAX_BOUNDED_OPS,
            });
        }
    }
    Ok(out)
}

/// Lower the full validated desktop execution sequence (`Spinal`, `Drag`, `KeyCombo`, `TypeText`, `Scroll`).
pub fn lower_to_desktop_client_ops(
    intents: &[SolaceActionIntent],
) -> Result<Vec<SolaceDesktopExecOp>, SolaceLoweringError> {
    let mut out = Vec::new();
    for intent in intents {
        match intent {
            SolaceActionIntent::PointerMove { x_px, y_px } => {
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::PointerMove {
                    x_px: x,
                    y_px: y,
                }));
            }
            SolaceActionIntent::Click {
                x_px,
                y_px,
                button,
                tap_count,
                ..
            } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                if !(*tap_count >= 1 && *tap_count <= 3) {
                    return Err(SolaceLoweringError::InvalidTapCount(*tap_count));
                }
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                for _ in 0..*tap_count {
                    out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::ButtonClick {
                        button: *button,
                        x_px: x,
                        y_px: y,
                    }));
                }
            }
            SolaceActionIntent::Drag {
                start_x_px,
                start_y_px,
                end_x_px,
                end_y_px,
                button,
            } => {
                if !(*button >= 1 && *button <= 3) {
                    return Err(SolaceLoweringError::InvalidButton(*button));
                }
                let (sx, sy) = check_coord_u16(*start_x_px, *start_y_px)?;
                let (ex, ey) = check_coord_u16(*end_x_px, *end_y_px)?;
                out.push(SolaceDesktopExecOp::Drag {
                    start_x_px: sx,
                    start_y_px: sy,
                    end_x_px: ex,
                    end_y_px: ey,
                    button: *button,
                });
            }
            SolaceActionIntent::KeyTap { keycode } => {
                if !is_valid_solace_keycode(*keycode) {
                    return Err(SolaceLoweringError::ForbiddenKeycode(*keycode));
                }
                out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::KeyTap {
                    keycode: *keycode,
                }));
            }
            SolaceActionIntent::KeyCombo { modifiers, keycode } => {
                validate_key_combo(modifiers, *keycode)?;
                out.push(SolaceDesktopExecOp::KeyCombo {
                    modifiers: modifiers.clone(),
                    keycode: *keycode,
                });
            }
            SolaceActionIntent::TypeText {
                mark_id,
                text_utf8,
                password_field,
            } => {
                let chars = text_utf8.chars().count();
                if chars > SOLACE_MAX_TYPE_TEXT_CHARS {
                    return Err(SolaceLoweringError::TextTooLong {
                        chars,
                        max: SOLACE_MAX_TYPE_TEXT_CHARS,
                    });
                }
                out.push(SolaceDesktopExecOp::TypeText {
                    mark_id: *mark_id,
                    text_utf8: text_utf8.clone(),
                    password_field: *password_field,
                });
            }
            SolaceActionIntent::Scroll {
                x_px,
                y_px,
                delta_x,
                delta_y,
            } => {
                let (x, y) = check_coord_u16(*x_px, *y_px)?;
                if delta_x.abs() > SOLACE_MAX_SCROLL_DELTA || delta_y.abs() > SOLACE_MAX_SCROLL_DELTA
                {
                    return Err(SolaceLoweringError::ScrollDeltaOutOfRange {
                        delta_x: *delta_x,
                        delta_y: *delta_y,
                    });
                }
                out.push(SolaceDesktopExecOp::Scroll {
                    x_px: x,
                    y_px: y,
                    delta_x: *delta_x as i8,
                    delta_y: *delta_y as i8,
                });
            }
            SolaceActionIntent::ReleaseAll => {
                out.push(SolaceDesktopExecOp::Spinal(BoundedGuiOp::ReleaseAll));
            }
            SolaceActionIntent::Annotate { .. }
            | SolaceActionIntent::ClearOverlay
            | SolaceActionIntent::Rollback { .. } => {}
        }
        if out.len() > SOLACE_MAX_BOUNDED_OPS {
            return Err(SolaceLoweringError::OpCeilingExceeded {
                count: out.len(),
                max: SOLACE_MAX_BOUNDED_OPS,
            });
        }
    }
    Ok(out)
}

const SENSITIVE_KEYWORDS: &[&str] = &[
    "삭제",
    "비우기",
    "포맷",
    "초기화",
    "결제",
    "송금",
    "전송",
    "제출",
    "보내기",
    "종료",
    "재부팅",
    "delete",
    "format",
    "wipe",
    "pay",
    "send",
    "submit",
    "sudo",
    "rm ",
];

fn contains_sensitive_keyword(text: &str) -> bool {
    let lc = text.to_lowercase();
    SENSITIVE_KEYWORDS.iter().any(|k| lc.contains(k))
}

fn intent_is_actuation(intent: &SolaceActionIntent) -> bool {
    matches!(
        intent,
        SolaceActionIntent::PointerMove { .. }
            | SolaceActionIntent::Click { .. }
            | SolaceActionIntent::Drag { .. }
            | SolaceActionIntent::KeyTap { .. }
            | SolaceActionIntent::KeyCombo { .. }
            | SolaceActionIntent::TypeText { .. }
            | SolaceActionIntent::Scroll { .. }
            | SolaceActionIntent::ReleaseAll
    )
}

fn find_element_covering_point(
    elements: &[SolaceElementRef],
    x_px: i32,
    y_px: i32,
) -> Option<&SolaceElementRef> {
    elements.iter().find(|e| point_in_rect(e.bounds, x_px, y_px))
}

fn clamp_overlay_bounds(monitors: &[MonitorRect], bounds: [i32; 4]) -> [i32; 4] {
    let [x, y, w, h] = bounds;
    let cw = w.max(24);
    let ch = h.max(24);
    let cx = x.saturating_add(cw / 2);
    let cy = y.saturating_add(ch / 2);
    if let Some((px, py, _)) = clamp_to_monitor_union(monitors, cx, cy) {
        [i32::from(px) - cw / 2, i32::from(py) - ch / 2, cw, ch]
    } else {
        [x, y, cw, ch]
    }
}

/// Compile parsed intents into a fail-closed [`SolaceActionPlan`].
#[must_use]
pub fn compile_solace_action_plan(
    plan_id: impl Into<String>,
    req: &SolacePlanRequest,
    ranked_elements: &[SolaceElementRef],
    assistant_message_ko: String,
    intents: Vec<SolaceActionIntent>,
) -> SolaceActionPlan {
    let plan_id = plan_id.into();
    // [P0-BUG-02]: Evaluate taint across BOTH unranked `req.elements` (including elements ranked
    // past the 64-element Set-of-Mark ceiling, excluding Solace's own window) AND `ranked_elements`,
    // without the broken `!ranked_elements.is_empty()` short-circuit!
    let tainted_context = req
        .elements
        .iter()
        .filter(|e| !is_self_solace_app(&e.app_name))
        .any(|e| e.tainted || is_untrusted_content_app(&e.app_name))
        || ranked_elements.iter().any(|e| e.tainted);

    if req.mode == SolaceMode::GuideOnly {
        let mut overlay_ops = Vec::new();
        let mut step_ord: u8 = 0;
        for intent in &intents {
            match intent {
                SolaceActionIntent::ClearOverlay => overlay_ops.push(SolaceOverlayOp::ClearAll),
                SolaceActionIntent::Annotate {
                    mark_id,
                    bounds,
                    caption,
                } => {
                    step_ord = step_ord.saturating_add(1);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, *bounds),
                        caption: caption.clone(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::Click {
                    mark_id,
                    x_px,
                    y_px,
                    ..
                } => {
                    step_ord = step_ord.saturating_add(1);
                    let raw_bounds = mark_id
                        .and_then(|id| find_element_by_mark(ranked_elements, id))
                        .map_or([x_px - 24, y_px - 24, 48, 48], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, raw_bounds),
                        caption: "안내 모드: 여기를 직접 클릭해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::PointerMove { x_px, y_px }
                | SolaceActionIntent::Scroll { x_px, y_px, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: None,
                        bounds: clamp_overlay_bounds(&req.monitors, [x_px - 24, y_px - 24, 48, 48]),
                        caption: "안내 모드: 이 영역을 확인해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::Drag {
                    start_x_px,
                    start_y_px,
                    end_x_px,
                    end_y_px,
                    ..
                } => {
                    let from_clamped =
                        clamp_to_monitor_union(&req.monitors, *start_x_px, *start_y_px)
                            .map_or([*start_x_px, *start_y_px], |(x, y, _)| {
                                [i32::from(x), i32::from(y)]
                            });
                    let to_clamped = clamp_to_monitor_union(&req.monitors, *end_x_px, *end_y_px)
                        .map_or([*end_x_px, *end_y_px], |(x, y, _)| [i32::from(x), i32::from(y)]);
                    overlay_ops.push(SolaceOverlayOp::Arrow {
                        from_px: from_clamped,
                        to_px: to_clamped,
                        label: Some("안내 모드: 드래그 방향".to_owned()),
                    });
                }
                SolaceActionIntent::TypeText { mark_id, .. } => {
                    step_ord = step_ord.saturating_add(1);
                    let raw_bounds = mark_id
                        .and_then(|id| find_element_by_mark(ranked_elements, id))
                        .map_or([40, 40, 120, 40], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: *mark_id,
                        bounds: clamp_overlay_bounds(&req.monitors, raw_bounds),
                        caption: "안내 모드: 이 입력란에 직접 입력해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::KeyTap { .. } | SolaceActionIntent::KeyCombo { .. } => {
                    step_ord = step_ord.saturating_add(1);
                    let fallback = ranked_elements
                        .first()
                        .map_or([40, 40, 120, 40], |e| e.bounds);
                    overlay_ops.push(SolaceOverlayOp::Spotlight {
                        mark_id: None,
                        bounds: clamp_overlay_bounds(&req.monitors, fallback),
                        caption: "안내 모드: 키보드 단축키를 직접 입력해 주세요".to_owned(),
                        step_ordinal: step_ord,
                    });
                }
                SolaceActionIntent::ReleaseAll | SolaceActionIntent::Rollback { .. } => {}
            }
        }
        let plan_sha256 = SolaceActionPlan::compute_plan_sha256_with_context(
            &req.session_id,
            req.mode,
            req.motion_profile,
            tainted_context,
            &intents,
            &[],
            &[],
        );
        return SolaceActionPlan {
            plan_id,
            session_id: req.session_id.clone(),
            mode: req.mode,
            motion_profile: req.motion_profile,
            risk_tier: SolaceRiskTier::ReadOnly,
            requires_approval: false,
            tainted_context,
            assistant_message_ko,
            intents,
            overlay_ops,
            bounded_gui_ops: Vec::new(),
            desktop_exec_ops: Vec::new(),
            plan_sha256,
        };
    }

    let mut blocked_reason: Option<String> = None;
    let mut sensitive = false;
    let mut has_actuation = false;
    let mut overlay_ops = Vec::new();
    let mut step_ord: u8 = 0;

    if contains_sensitive_keyword(&req.goal) {
        sensitive = true;
    }

    for intent in &intents {
        if intent_is_actuation(intent) {
            has_actuation = true;
        }
        match intent {
            SolaceActionIntent::ClearOverlay => overlay_ops.push(SolaceOverlayOp::ClearAll),
            SolaceActionIntent::Annotate {
                mark_id,
                bounds,
                caption,
            } => {
                step_ord = step_ord.saturating_add(1);
                overlay_ops.push(SolaceOverlayOp::Spotlight {
                    mark_id: *mark_id,
                    bounds: clamp_overlay_bounds(&req.monitors, *bounds),
                    caption: caption.clone(),
                    step_ordinal: step_ord,
                });
            }
            SolaceActionIntent::PointerMove { x_px, y_px } => {
                if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                    blocked_reason = Some(format!(
                        "PointerMove ({x_px}, {y_px}) outside active monitor union"
                    ));
                    break;
                }
                if req
                    .solace_window_bounds
                    .is_some_and(|sw| point_in_rect(sw, *x_px, *y_px))
                {
                    blocked_reason =
                        Some("PointerMove inside Solace own window blocked".to_owned());
                    break;
                }
                overlay_ops.push(SolaceOverlayOp::CursorEvent {
                    actor_id: None,
                    kind: "move".to_owned(),
                    coord: Some([*x_px, *y_px]),
                    bounds: None,
                    label: None,
                    password: false,
                });
            }
            SolaceActionIntent::Click {
                mark_id,
                x_px,
                y_px,
                ..
            } => {
                if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                    blocked_reason = Some(format!(
                        "Click ({x_px}, {y_px}) outside active monitor union (dead-zone/off-screen rejected)"
                    ));
                    break;
                }
                if req
                    .solace_window_bounds
                    .is_some_and(|sw| point_in_rect(sw, *x_px, *y_px))
                {
                    blocked_reason = Some("Click targeting Solace own window blocked".to_owned());
                    break;
                }
                let target_el = mark_id
                    .and_then(|id| find_element_by_mark(ranked_elements, id))
                    .or_else(|| find_element_covering_point(ranked_elements, *x_px, *y_px));
                let mut is_pw = false;
                if let Some(el) = target_el {
                    if el.is_password
                        || is_terminal_or_auth_app(&el.app_name, &el.role)
                        || contains_sensitive_keyword(&el.label)
                    {
                        sensitive = true;
                    }
                    is_pw = el.is_password;
                }
                overlay_ops.push(SolaceOverlayOp::CursorEvent {
                    actor_id: None,
                    kind: "click".to_owned(),
                    coord: Some([*x_px, *y_px]),
                    bounds: target_el.map(|e| e.bounds),
                    label: if is_pw {
                        None
                    } else {
                        target_el.map(|e| e.label.clone())
                    },
                    password: is_pw,
                });
            }
            SolaceActionIntent::Drag {
                start_x_px,
                start_y_px,
                end_x_px,
                end_y_px,
                ..
            } => {
                if !point_in_monitor_union(&req.monitors, *start_x_px, *start_y_px)
                    || !point_in_monitor_union(&req.monitors, *end_x_px, *end_y_px)
                {
                    blocked_reason = Some("Drag start/end outside active monitor union".to_owned());
                    break;
                }
                // [P1-BUG-10]: Reject not only endpoints inside Solace's own window, but ANY drag
                // segment crossing through `solace_window_bounds`!
                if req.solace_window_bounds.is_some_and(|sw| {
                    segment_intersects_rect(sw, *start_x_px, *start_y_px, *end_x_px, *end_y_px)
                }) {
                    blocked_reason =
                        Some("Drag trajectory intersecting Solace own window blocked".to_owned());
                    break;
                }
                overlay_ops.push(SolaceOverlayOp::Arrow {
                    from_px: [*start_x_px, *start_y_px],
                    to_px: [*end_x_px, *end_y_px],
                    label: Some("드래그".to_owned()),
                });
            }
            SolaceActionIntent::KeyTap { keycode } => {
                if !is_valid_solace_keycode(*keycode) {
                    blocked_reason = Some(format!("Forbidden Linux keycode {keycode}"));
                    break;
                }
                if tainted_context && (*keycode == 28 || *keycode == 96) {
                    sensitive = true;
                }
                if ranked_elements.iter().any(|e| {
                    e.focused && (e.is_password || is_terminal_or_auth_app(&e.app_name, &e.role))
                }) {
                    sensitive = true;
                }
            }
            SolaceActionIntent::KeyCombo { modifiers, keycode } => {
                if let Err(err) = validate_key_combo(modifiers, *keycode) {
                    blocked_reason = Some(err.to_string());
                    break;
                }
                if tainted_context {
                    sensitive = true;
                }
                if ranked_elements.iter().any(|e| {
                    e.focused && (e.is_password || is_terminal_or_auth_app(&e.app_name, &e.role))
                }) {
                    sensitive = true;
                }
            }
            SolaceActionIntent::TypeText {
                mark_id,
                text_utf8,
                password_field,
            } => {
                let target_el = mark_id.and_then(|id| find_element_by_mark(ranked_elements, id));
                let target_pw = *password_field
                    || target_el.is_some_and(|e| e.is_password)
                    || ranked_elements.iter().any(|e| e.focused && e.is_password);
                if target_pw
                    || tainted_context
                    || contains_sensitive_keyword(text_utf8)
                    || target_el.is_some_and(|e| is_terminal_or_auth_app(&e.app_name, &e.role))
                    || ranked_elements
                        .iter()
                        .any(|e| e.focused && is_terminal_or_auth_app(&e.app_name, &e.role))
                {
                    sensitive = true;
                }
                overlay_ops.push(SolaceOverlayOp::CursorEvent {
                    actor_id: None,
                    kind: "typing".to_owned(),
                    coord: target_el
                        .map(|e| [e.bounds[0] + e.bounds[2] / 2, e.bounds[1] + e.bounds[3] / 2]),
                    bounds: target_el.map(|e| e.bounds),
                    label: None,
                    password: target_pw,
                });
            }
            SolaceActionIntent::Scroll { x_px, y_px, .. } => {
                if !point_in_monitor_union(&req.monitors, *x_px, *y_px) {
                    blocked_reason = Some(format!(
                        "Scroll ({x_px}, {y_px}) outside active monitor union"
                    ));
                    break;
                }
                if req
                    .solace_window_bounds
                    .is_some_and(|sw| point_in_rect(sw, *x_px, *y_px))
                {
                    blocked_reason = Some("Scroll targeting Solace own window blocked".to_owned());
                    break;
                }
            }
            SolaceActionIntent::ReleaseAll => {}
            SolaceActionIntent::Rollback { .. } => {
                sensitive = true;
            }
        }
    }

    let lowered_spinal = if blocked_reason.is_none() {
        match lower_to_bounded_gui_ops(&intents) {
            Ok(ops) => ops,
            Err(err) => {
                blocked_reason = Some(err.to_string());
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    let lowered_desktop = if blocked_reason.is_none() {
        match lower_to_desktop_client_ops(&intents) {
            Ok(ops) => ops,
            Err(err) => {
                blocked_reason = Some(err.to_string());
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    if let Some(reason) = blocked_reason {
        let msg = if assistant_message_ko.trim().is_empty() {
            format!("안전 정책에 의해 조작이 차단되었습니다: {reason}")
        } else {
            format!("{assistant_message_ko} (차단됨: {reason})")
        };
        let plan_sha256 = SolaceActionPlan::compute_plan_sha256_with_context(
            &req.session_id,
            req.mode,
            req.motion_profile,
            tainted_context,
            &intents,
            &[],
            &[],
        );
        return SolaceActionPlan {
            plan_id,
            session_id: req.session_id.clone(),
            mode: req.mode,
            motion_profile: req.motion_profile,
            risk_tier: SolaceRiskTier::Blocked,
            requires_approval: false,
            tainted_context,
            assistant_message_ko: msg,
            intents,
            overlay_ops: Vec::new(),
            bounded_gui_ops: Vec::new(),
            desktop_exec_ops: Vec::new(),
            plan_sha256,
        };
    }

    let risk_tier = if !has_actuation {
        SolaceRiskTier::ReadOnly
    } else if sensitive {
        SolaceRiskTier::SensitiveRequiresApproval
    } else {
        SolaceRiskTier::LowGui
    };

    let requires_approval = has_actuation
        && (req.mode == SolaceMode::CoPilot
            || risk_tier == SolaceRiskTier::SensitiveRequiresApproval);

    let plan_sha256 = SolaceActionPlan::compute_plan_sha256_with_context(
        &req.session_id,
        req.mode,
        req.motion_profile,
        tainted_context,
        &intents,
        &lowered_spinal,
        &lowered_desktop,
    );

    SolaceActionPlan {
        plan_id,
        session_id: req.session_id.clone(),
        mode: req.mode,
        motion_profile: req.motion_profile,
        risk_tier,
        requires_approval,
        tainted_context,
        assistant_message_ko,
        intents,
        overlay_ops,
        bounded_gui_ops: lowered_spinal,
        desktop_exec_ops: lowered_desktop,
        plan_sha256,
    }
}
