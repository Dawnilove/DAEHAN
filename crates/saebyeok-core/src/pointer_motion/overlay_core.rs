// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `SpringCursor`, `OverlayCore`, `OverlayEvent` (`S-01` / `S-02` redaction), `NaN`-safe physics
//! guards, phase-continuous `anim_ms` wrapping, and `i64`-promoted `clip_sprite_to_window`.

use std::collections::VecDeque;

use saebyeok_contract::{
    validate_solace_actor_id, SOLACE_DEFAULT_ACTOR_ID, SOLACE_MAX_ACTOR_ID_LEN,
    SOLACE_REDACTED_MASK,
};

use crate::json_mini::JsonValue;

pub const REDACTED_MASK: &str = SOLACE_REDACTED_MASK;
pub const MIN_OVERLAY_SLOTS: usize = 1;
pub const DEFAULT_OVERLAY_SLOTS: usize = 4;
pub const HARD_MAX_SLOTS: usize = 16;
pub const DEFAULT_ACTOR_ID: &str = SOLACE_DEFAULT_ACTOR_ID;
pub const MAX_ACTOR_ID_LEN: usize = SOLACE_MAX_ACTOR_ID_LEN;
pub const MAX_QUEUED_EVENTS: usize = 64;
pub const DEFAULT_SPRING_OMEGA: f32 = 30.0;
pub const MOTION_BLUR_SPEED_THRESHOLD: f32 = 420.0;
pub const MOTION_BLUR_SAMPLES: usize = 5;
pub const MOTION_BLUR_SHUTTER_SEC: f32 = 0.022;
pub const MOTION_BLUR_MAX_TRAIL_PX: f32 = 46.0;
pub const CLICK_SQUASH_MIN: f32 = 0.84;
pub const CLICK_SQUASH_MS: f32 = 140.0;
pub const RIPPLE_DURATION_MS: f32 = 340.0;
pub const RIPPLE_INNER_DELAY_MS: f32 = 32.0;
pub const TYPING_DOT_STEP_MS: u32 = 260;
pub const THINKING_DOT_STEP_MS: u32 = 450;
pub const THINKING_BREATH_PERIOD_MS: f32 = 1800.0;
pub const THINKING_BREATH_ALPHA_MIN: f32 = 0.55;
pub const THINKING_BREATH_ALPHA_MAX: f32 = 1.0;
pub const DEFAULT_THINKING_LABEL: &str = "생각 중";
pub const IDLE_HOLD_MS: f32 = 1400.0;
pub const THINKING_HOLD_MS: f32 = 12_000.0;
pub const IDLE_FADE_MS: f32 = 300.0;
pub const MAX_BADGE_CHARS: usize = 28;

/// Exact LCM (`70,200 ms`) of `1800 ms` (breath), `3 * 450 = 1350 ms` (thinking dots), and
/// `3 * 260 = 780 ms` (typing dots), preventing `f32` precision loss over long sessions with
/// `0.0` phase discontinuity.
const ANIM_WRAP_PERIOD_MS: f32 = 70_200.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayKind {
    Move,
    Click,
    Typing,
    Key,
    Read,
    Thinking,
    Hide,
}

impl OverlayKind {
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "move" => Some(Self::Move),
            "click" => Some(Self::Click),
            "typing" => Some(Self::Typing),
            "key" => Some(Self::Key),
            "read" => Some(Self::Read),
            "thinking" => Some(Self::Thinking),
            "hide" => Some(Self::Hide),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Move => "move",
            Self::Click => "click",
            Self::Typing => "typing",
            Self::Key => "key",
            Self::Read => "read",
            Self::Thinking => "thinking",
            Self::Hide => "hide",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayEvent {
    pub kind: OverlayKind,
    pub actor_id: Option<String>,
    pub max_slots: Option<usize>,
    pub target_hwnd: Option<u64>,
    pub bounds: Option<[i32; 4]>,
    pub coord: Option<[i32; 2]>,
    pub label: Option<String>,
    pub password: bool,
    pub enabled: Option<bool>,
}

#[must_use]
pub fn clamp_max_slots(raw: i64) -> usize {
    raw.clamp(MIN_OVERLAY_SLOTS as i64, HARD_MAX_SLOTS as i64) as usize
}

pub fn parse_max_slots(v: &JsonValue) -> Result<Option<usize>, &'static str> {
    match v.get("max_slots") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Int(i)) => Ok(Some(clamp_max_slots(*i))),
        Some(JsonValue::Uint(u)) => Ok(Some(clamp_max_slots((*u).min(i64::MAX as u64) as i64))),
        Some(JsonValue::Float(f)) if f.is_finite() => Ok(Some(clamp_max_slots(f.round() as i64))),
        Some(_) => Err("invalid max_slots"),
    }
}

pub fn parse_overlay_actor_id(v: &JsonValue) -> Result<Option<String>, &'static str> {
    match v.get("actor_id") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => validate_solace_actor_id(Some(s)).map(Some),
        Some(_) => Err("invalid actor_id type"),
    }
}

impl OverlayEvent {
    #[must_use]
    pub fn hide() -> Self {
        Self {
            kind: OverlayKind::Hide,
            actor_id: None,
            max_slots: None,
            target_hwnd: None,
            bounds: None,
            coord: None,
            label: None,
            password: false,
            enabled: None,
        }
    }

    #[must_use]
    pub fn hide_actor(actor_id: impl Into<String>) -> Self {
        Self {
            actor_id: Some(actor_id.into()),
            ..Self::hide()
        }
    }

    #[must_use]
    pub fn toggle_enabled(enabled: bool) -> Self {
        Self {
            enabled: Some(enabled),
            ..Self::hide()
        }
    }

    pub fn from_cursor_event(
        actor_id: Option<&str>,
        kind_str: &str,
        coord: Option<[i32; 2]>,
        bounds: Option<[i32; 4]>,
        raw_label: Option<&str>,
        password: bool,
    ) -> Result<Self, &'static str> {
        let kind = OverlayKind::parse(kind_str).ok_or("unknown overlay_event kind")?;
        let validated_actor = match actor_id {
            None => None,
            Some(a) => Some(validate_solace_actor_id(Some(a))?),
        };
        let label = if password || kind == OverlayKind::Typing {
            None
        } else {
            sanitize_badge(raw_label)
        };
        Ok(Self {
            kind,
            actor_id: validated_actor,
            max_slots: None,
            target_hwnd: None,
            bounds,
            coord,
            label,
            password,
            enabled: None,
        })
    }

    #[must_use]
    pub fn effective_actor_id(&self) -> &str {
        self.actor_id.as_deref().unwrap_or(DEFAULT_ACTOR_ID)
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, &'static str> {
        let enabled = match v.get("enabled") {
            Some(JsonValue::Bool(b)) => Some(*b),
            _ => None,
        };
        let max_slots = parse_max_slots(v)?;
        let actor_id = parse_overlay_actor_id(v)?;
        let kind = match v.get("kind").and_then(JsonValue::as_str) {
            Some(k) => OverlayKind::parse(k).ok_or("unknown overlay_event kind")?,
            None if enabled.is_some() || max_slots.is_some() => OverlayKind::Hide,
            None => return Err("overlay_event requires kind"),
        };

        let target_hwnd = match v.get("target_hwnd") {
            Some(JsonValue::Uint(u)) if *u > 0 => Some(*u),
            Some(JsonValue::Int(i)) if *i > 0 => Some(*i as u64),
            Some(JsonValue::Float(f)) if f.is_finite() && *f > 0.0 => Some(*f as u64),
            _ => None,
        };

        let bounds = parse_i32_array::<4>(v.get("bounds"));
        let coord = parse_i32_array::<2>(v.get("coord"));
        let password = matches!(v.get("password"), Some(JsonValue::Bool(true)));

        let label = if password || kind == OverlayKind::Typing {
            None
        } else {
            sanitize_badge(v.get("label").and_then(JsonValue::as_str))
        };

        Ok(Self {
            kind,
            actor_id,
            max_slots,
            target_hwnd,
            bounds,
            coord,
            label,
            password,
            enabled,
        })
    }
}

pub fn enqueue_overlay_event(
    queue: &mut VecDeque<OverlayEvent>,
    event: OverlayEvent,
    max_queue: usize,
) {
    if matches!(event.kind, OverlayKind::Move | OverlayKind::Thinking)
        && !event.password
        && event.enabled.is_none()
        && event.max_slots.is_none()
    {
        if let Some(last) = queue.back_mut() {
            if last.kind == event.kind
                && !last.password
                && last.enabled.is_none()
                && last.max_slots.is_none()
                && last.target_hwnd == event.target_hwnd
                && last.effective_actor_id() == event.effective_actor_id()
            {
                *last = event;
                return;
            }
        }
    }
    let cap = max_queue.max(1);
    while queue.len() >= cap {
        queue.pop_front();
    }
    queue.push_back(event);
}

fn parse_i32_array<const N: usize>(v: Option<&JsonValue>) -> Option<[i32; N]> {
    let arr = v?.as_array()?;
    if arr.len() != N {
        return None;
    }
    let mut out = [0i32; N];
    for (slot, item) in out.iter_mut().zip(arr.iter()) {
        *slot = match item {
            JsonValue::Int(i) => (*i).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
            JsonValue::Uint(u) => (*u).min(i32::MAX as u64) as i32,
            JsonValue::Float(f) if f.is_finite() => {
                f.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
            }
            _ => return None,
        };
    }
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecyclePhase {
    Inactive,
    Active,
    Fading,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhostSample {
    pub dx: f32,
    pub dy: f32,
    pub alpha: f32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingVisual {
    pub radius: f32,
    pub alpha: f32,
    pub stroke_width: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualRippleSample {
    pub x: f32,
    pub y: f32,
    pub outer: RingVisual,
    pub inner: Option<RingVisual>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillMode {
    Typing,
    Key,
    Read,
    Thinking,
}

#[must_use]
pub fn thinking_breath_alpha_at(anim_ms: f32) -> f32 {
    if !anim_ms.is_finite() {
        return THINKING_BREATH_ALPHA_MAX;
    }
    let phase = ((anim_ms.max(0.0) % THINKING_BREATH_PERIOD_MS) / THINKING_BREATH_PERIOD_MS)
        * core::f32::consts::TAU;
    let wave = 0.5 * (1.0 + phase.cos());
    (THINKING_BREATH_ALPHA_MIN + (THINKING_BREATH_ALPHA_MAX - THINKING_BREATH_ALPHA_MIN) * wave)
        .clamp(THINKING_BREATH_ALPHA_MIN, THINKING_BREATH_ALPHA_MAX)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PillVisual {
    pub mode: PillMode,
    pub text: String,
    pub locked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClippedPlacement {
    pub screen_origin: [i32; 2],
    pub local_clip: [i32; 4],
}

/// Analytic 2D critically damped harmonic oscillator (`zeta = 1.0`, `0%` overshoot, `NaN`-guarded).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringCursor {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub target_x: f32,
    pub target_y: f32,
    pub omega: f32,
    pub initialized: bool,
}

impl Default for SpringCursor {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            target_x: 0.0,
            target_y: 0.0,
            omega: DEFAULT_SPRING_OMEGA,
            initialized: false,
        }
    }
}

impl SpringCursor {
    pub fn set_target(&mut self, tx: f32, ty: f32) {
        if !tx.is_finite() || !ty.is_finite() {
            return;
        }
        self.target_x = tx;
        self.target_y = ty;
        if !self.initialized {
            self.x = tx;
            self.y = ty;
            self.vx = 0.0;
            self.vy = 0.0;
            self.initialized = true;
        }
    }

    pub fn step(&mut self, dt_sec: f32) {
        if !self.initialized
            || !dt_sec.is_finite()
            || dt_sec <= 0.0
            || !self.omega.is_finite()
            || self.omega <= 0.0
        {
            return;
        }
        let dt = dt_sec.min(0.1);
        let w = self.omega;
        let exp_term = (-w * dt).exp();

        let dx = self.x - self.target_x;
        let c2x = self.vx + w * dx;
        self.x = self.target_x + (dx + c2x * dt) * exp_term;
        self.vx = (c2x - w * (dx + c2x * dt)) * exp_term;

        let dy = self.y - self.target_y;
        let c2y = self.vy + w * dy;
        self.y = self.target_y + (dy + c2y * dt) * exp_term;
        self.vy = (c2y - w * (dy + c2y * dt)) * exp_term;

        if self.distance_to_target() < 0.25 && self.speed() < 8.0 {
            self.x = self.target_x;
            self.y = self.target_y;
            self.vx = 0.0;
            self.vy = 0.0;
        }
    }

    #[must_use]
    pub fn speed(&self) -> f32 {
        self.vx.hypot(self.vy)
    }

    #[must_use]
    pub fn distance_to_target(&self) -> f32 {
        (self.x - self.target_x).hypot(self.y - self.target_y)
    }

    #[must_use]
    pub fn motion_blur_samples(&self, count: usize) -> Vec<GhostSample> {
        let speed = self.speed();
        if !speed.is_finite() || speed <= MOTION_BLUR_SPEED_THRESHOLD {
            return Vec::new();
        }
        let n = count.clamp(4, 6);
        let trail_len = ((speed - MOTION_BLUR_SPEED_THRESHOLD) * MOTION_BLUR_SHUTTER_SEC)
            .clamp(2.5, MOTION_BLUR_MAX_TRAIL_PX);
        let intensity = ((speed - MOTION_BLUR_SPEED_THRESHOLD) / 1400.0).clamp(0.12, 1.0);
        let ux = -self.vx / speed;
        let uy = -self.vy / speed;

        let mut out = Vec::with_capacity(n);
        for i in 1..=n {
            let frac = (i as f32) / (n as f32);
            let dist = trail_len * frac;
            let falloff = 1.0 - 0.15 * ((i - 1) as f32);
            out.push(GhostSample {
                dx: ux * dist,
                dy: uy * dist,
                alpha: (0.36 * intensity * falloff).clamp(0.02, 0.40),
                scale: 1.0 - 0.04 * frac,
            });
        }
        out
    }
}

#[derive(Debug, Clone)]
struct RippleInstance {
    x: f32,
    y: f32,
    elapsed_ms: f32,
}

#[derive(Debug, Clone)]
struct PillState {
    mode: PillMode,
    base_label: String,
    locked: bool,
    anim_ms: f32,
    ttl_ms: f32,
}

/// Pure single-actor overlay state machine (spring cursor, squash, dual ripples, badge, idle fade).
#[derive(Debug, Clone)]
pub struct OverlayCore {
    pub enabled: bool,
    pub phase: LifecyclePhase,
    pub target_hwnd: Option<u64>,
    pub target_bounds: Option<[i32; 4]>,
    pub cursor: SpringCursor,
    squash_elapsed_ms: Option<f32>,
    ripples: Vec<RippleInstance>,
    pill: Option<PillState>,
    hold_ms: f32,
    idle_ms: f32,
    master_alpha: f32,
}

impl Default for OverlayCore {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayCore {
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: true,
            phase: LifecyclePhase::Inactive,
            target_hwnd: None,
            target_bounds: None,
            cursor: SpringCursor::default(),
            squash_elapsed_ms: None,
            ripples: Vec::new(),
            pill: None,
            hold_ms: IDLE_HOLD_MS,
            idle_ms: 0.0,
            master_alpha: 0.0,
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.force_hide();
        }
    }

    pub fn apply(&mut self, ev: OverlayEvent) {
        if let Some(en) = ev.enabled {
            self.enabled = en;
            if !en {
                self.force_hide();
                return;
            }
        }
        if !self.enabled || ev.kind == OverlayKind::Hide {
            self.force_hide();
            return;
        }

        if let Some(hwnd) = ev.target_hwnd {
            if self.target_hwnd != Some(hwnd) {
                self.target_hwnd = Some(hwnd);
                self.target_bounds = None;
            }
        } else if let Some(bounds) = ev.bounds {
            if self.target_bounds.is_none() {
                self.target_bounds = Some(bounds);
            }
        }

        let point = ev.coord.or_else(|| {
            ev.bounds.and_then(|[x, y, w, h]| {
                if w > 0 && h > 0 {
                    Some([x.saturating_add(w / 2), y.saturating_add(h / 2)])
                } else {
                    None
                }
            })
        });

        if let Some([px, py]) = point {
            self.cursor.set_target(px as f32, py as f32);
        } else if !self.cursor.initialized {
            return;
        }

        self.idle_ms = 0.0;
        self.hold_ms = if ev.kind == OverlayKind::Thinking {
            THINKING_HOLD_MS
        } else {
            IDLE_HOLD_MS
        };
        self.phase = LifecyclePhase::Active;
        self.master_alpha = 1.0;

        match ev.kind {
            OverlayKind::Move => {
                if ev.password {
                    self.pill = Some(PillState {
                        mode: PillMode::Read,
                        base_label: REDACTED_MASK.to_owned(),
                        locked: true,
                        anim_ms: 0.0,
                        ttl_ms: 1000.0,
                    });
                } else if self.pill.as_ref().is_some_and(|p| p.mode == PillMode::Thinking) {
                    self.pill = None;
                }
            }
            OverlayKind::Click => {
                self.squash_elapsed_ms = Some(0.0);
                let (rx, ry) = point
                    .map(|[x, y]| (x as f32, y as f32))
                    .unwrap_or((self.cursor.target_x, self.cursor.target_y));
                if self.ripples.len() >= 4 {
                    self.ripples.remove(0);
                }
                self.ripples.push(RippleInstance {
                    x: rx,
                    y: ry,
                    elapsed_ms: 0.0,
                });
                if ev.password {
                    self.pill = Some(PillState {
                        mode: PillMode::Key,
                        base_label: REDACTED_MASK.to_owned(),
                        locked: true,
                        anim_ms: 0.0,
                        ttl_ms: 1450.0,
                    });
                } else if let Some(lbl) = sanitize_badge(ev.label.as_deref()) {
                    self.pill = Some(PillState {
                        mode: PillMode::Key,
                        base_label: lbl,
                        locked: false,
                        anim_ms: 0.0,
                        ttl_ms: 1350.0,
                    });
                } else if self.pill.as_ref().is_some_and(|p| p.mode == PillMode::Thinking) {
                    self.pill = None;
                }
            }
            OverlayKind::Typing => {
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    ("typing".to_owned(), false)
                };
                self.pill = Some(PillState {
                    mode: PillMode::Typing,
                    base_label,
                    locked,
                    anim_ms: self
                        .pill
                        .as_ref()
                        .filter(|p| p.mode == PillMode::Typing && p.locked == locked)
                        .map_or(0.0, |p| p.anim_ms),
                    ttl_ms: 1500.0,
                });
            }
            OverlayKind::Key => {
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    (
                        sanitize_badge(ev.label.as_deref()).unwrap_or_else(|| "키 입력".to_owned()),
                        false,
                    )
                };
                self.pill = Some(PillState {
                    mode: PillMode::Key,
                    base_label,
                    locked,
                    anim_ms: 0.0,
                    ttl_ms: 1500.0,
                });
            }
            OverlayKind::Read => {
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    (
                        sanitize_badge(ev.label.as_deref())
                            .unwrap_or_else(|| "화면 확인".to_owned()),
                        false,
                    )
                };
                self.pill = Some(PillState {
                    mode: PillMode::Read,
                    base_label,
                    locked,
                    anim_ms: 0.0,
                    ttl_ms: 1200.0,
                });
            }
            OverlayKind::Thinking => {
                self.squash_elapsed_ms = None;
                self.ripples.clear();
                let (base_label, locked) = if ev.password {
                    (REDACTED_MASK.to_owned(), true)
                } else {
                    (sanitize_thinking_base(ev.label.as_deref()), false)
                };
                let anim_ms = self
                    .pill
                    .as_ref()
                    .filter(|p| p.mode == PillMode::Thinking && p.locked == locked)
                    .map_or(0.0, |p| p.anim_ms);
                self.pill = Some(PillState {
                    mode: PillMode::Thinking,
                    base_label,
                    locked,
                    anim_ms,
                    ttl_ms: THINKING_HOLD_MS + IDLE_FADE_MS,
                });
            }
            OverlayKind::Hide => {}
        }
    }

    pub fn force_hide(&mut self) {
        self.phase = LifecyclePhase::Inactive;
        self.master_alpha = 0.0;
        self.ripples.clear();
        self.pill = None;
        self.squash_elapsed_ms = None;
        self.hold_ms = IDLE_HOLD_MS;
        self.idle_ms = IDLE_HOLD_MS + IDLE_FADE_MS;
    }

    pub fn step(&mut self, dt_ms: f32) {
        if self.phase == LifecyclePhase::Inactive || !self.enabled || !dt_ms.is_finite() {
            return;
        }
        let dt = dt_ms.max(0.0);
        self.cursor.step(dt / 1000.0);

        if let Some(sq) = &mut self.squash_elapsed_ms {
            *sq += dt;
            if *sq >= CLICK_SQUASH_MS {
                self.squash_elapsed_ms = None;
            }
        }

        for r in &mut self.ripples {
            r.elapsed_ms += dt;
        }
        self.ripples.retain(|r| r.elapsed_ms < RIPPLE_DURATION_MS);

        if let Some(p) = &mut self.pill {
            p.anim_ms = (p.anim_ms + dt) % ANIM_WRAP_PERIOD_MS;
            p.ttl_ms -= dt;
            if p.ttl_ms <= 0.0 {
                self.pill = None;
            }
        }

        self.idle_ms += dt;
        let hold = self.hold_ms;
        if self.idle_ms < hold {
            self.phase = LifecyclePhase::Active;
            self.master_alpha = 1.0;
        } else if self.idle_ms < hold + IDLE_FADE_MS {
            self.phase = LifecyclePhase::Fading;
            let u = (self.idle_ms - hold) / IDLE_FADE_MS;
            self.master_alpha = (1.0 - u).clamp(0.0, 1.0);
        } else {
            self.force_hide();
        }
    }

    #[must_use]
    pub const fn needs_tick(&self) -> bool {
        self.enabled && !matches!(self.phase, LifecyclePhase::Inactive)
    }

    #[must_use]
    pub const fn master_alpha(&self) -> f32 {
        self.master_alpha
    }

    #[must_use]
    pub fn is_thinking(&self) -> bool {
        self.pill.as_ref().is_some_and(|p| p.mode == PillMode::Thinking)
    }

    #[must_use]
    pub fn thinking_breath_alpha(&self) -> f32 {
        match &self.pill {
            Some(p) if p.mode == PillMode::Thinking && !p.locked => {
                thinking_breath_alpha_at(p.anim_ms)
            }
            _ => 1.0,
        }
    }

    #[must_use]
    pub fn cursor_scale(&self) -> f32 {
        match self.squash_elapsed_ms {
            None => 1.0,
            Some(t) => {
                let u = (t / CLICK_SQUASH_MS).clamp(0.0, 1.0);
                let ease = 1.0 - (1.0 - u) * (1.0 - u);
                CLICK_SQUASH_MIN + (1.0 - CLICK_SQUASH_MIN) * ease
            }
        }
    }

    #[must_use]
    pub fn motion_blur(&self) -> Vec<GhostSample> {
        self.cursor.motion_blur_samples(MOTION_BLUR_SAMPLES)
    }

    #[must_use]
    pub fn active_ripples(&self) -> Vec<DualRippleSample> {
        self.ripples
            .iter()
            .map(|r| {
                let u = (r.elapsed_ms / RIPPLE_DURATION_MS).clamp(0.0, 1.0);
                let ease_out = 1.0 - (1.0 - u).powi(3);
                let outer = RingVisual {
                    radius: 6.0 + 22.0 * ease_out,
                    alpha: (0.85 * (1.0 - u).powf(1.4)).clamp(0.0, 1.0),
                    stroke_width: 2.0,
                };
                let inner = if r.elapsed_ms >= RIPPLE_INNER_DELAY_MS {
                    let u_in = ((r.elapsed_ms - RIPPLE_INNER_DELAY_MS)
                        / (RIPPLE_DURATION_MS - RIPPLE_INNER_DELAY_MS))
                        .clamp(0.0, 1.0);
                    let ease_in = 1.0 - (1.0 - u_in).powi(3);
                    Some(RingVisual {
                        radius: 3.5 + 14.5 * ease_in,
                        alpha: (0.65 * (1.0 - u_in).powf(1.4)).clamp(0.0, 1.0),
                        stroke_width: 1.5,
                    })
                } else {
                    None
                };
                DualRippleSample {
                    x: r.x,
                    y: r.y,
                    outer,
                    inner,
                }
            })
            .collect()
    }

    #[must_use]
    pub fn active_pill(&self) -> Option<PillVisual> {
        let p = self.pill.as_ref()?;
        if p.locked {
            return Some(PillVisual {
                mode: p.mode,
                text: REDACTED_MASK.to_owned(),
                locked: true,
            });
        }
        let text = match p.mode {
            PillMode::Typing => {
                let dots = ((p.anim_ms as u32 / TYPING_DOT_STEP_MS) % 3) + 1;
                let suffix = match dots {
                    1 => ".",
                    2 => "..",
                    _ => "...",
                };
                format!("{}{suffix}", p.base_label)
            }
            PillMode::Thinking => {
                let dots = ((p.anim_ms as u32 / THINKING_DOT_STEP_MS) % 3) + 1;
                let suffix = match dots {
                    1 => ".",
                    2 => "..",
                    _ => "...",
                };
                format!("{}{suffix}", p.base_label)
            }
            PillMode::Key | PillMode::Read => p.base_label.clone(),
        };
        Some(PillVisual {
            mode: p.mode,
            text,
            locked: false,
        })
    }

    #[must_use]
    pub fn active_pill_for_slot(&self, ordinal: u8) -> Option<PillVisual> {
        let mut pill = self.active_pill()?;
        pill.text = format_slot_pill_text(ordinal, &pill);
        Some(pill)
    }

    #[must_use]
    pub fn placement(
        &self,
        sprite_size: [i32; 2],
        hotspot: [i32; 2],
        target_window_bounds: Option<[i32; 4]>,
    ) -> Option<ClippedPlacement> {
        if !self.needs_tick()
            || !self.cursor.initialized
            || !self.cursor.x.is_finite()
            || !self.cursor.y.is_finite()
        {
            return None;
        }
        let cx = self
            .cursor
            .x
            .round()
            .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
        let cy = self
            .cursor
            .y
            .round()
            .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
        clip_sprite_to_window(
            [cx, cy],
            sprite_size,
            hotspot,
            target_window_bounds.or(self.target_bounds),
        )
    }
}

/// Overflow-proof (`i64`-promoted) sprite-to-window clipper.
#[must_use]
pub fn clip_sprite_to_window(
    cursor_px: [i32; 2],
    sprite_size: [i32; 2],
    hotspot: [i32; 2],
    window_bounds: Option<[i32; 4]>,
) -> Option<ClippedPlacement> {
    let sw = i64::from(sprite_size[0]);
    let sh = i64::from(sprite_size[1]);
    if sw <= 0 || sh <= 0 {
        return None;
    }
    let cx = i64::from(cursor_px[0]);
    let cy = i64::from(cursor_px[1]);
    let ox = cx - i64::from(hotspot[0]);
    let oy = cy - i64::from(hotspot[1]);
    let ox_i32 = i32::try_from(ox).ok()?;
    let oy_i32 = i32::try_from(oy).ok()?;

    match window_bounds {
        None => Some(ClippedPlacement {
            screen_origin: [ox_i32, oy_i32],
            local_clip: [0, 0, sprite_size[0], sprite_size[1]],
        }),
        Some([wx_raw, wy_raw, ww_raw, wh_raw]) => {
            let ww = i64::from(ww_raw);
            let wh = i64::from(wh_raw);
            if ww <= 0 || wh <= 0 {
                return None;
            }
            let wx = i64::from(wx_raw);
            let wy = i64::from(wy_raw);
            let wx1 = wx + ww;
            let wy1 = wy + wh;
            if cx < wx || cx >= wx1 || cy < wy || cy >= wy1 {
                return None;
            }
            let ix0 = ox.max(wx);
            let iy0 = oy.max(wy);
            let ix1 = (ox + sw).min(wx1);
            let iy1 = (oy + sh).min(wy1);
            let iw = ix1 - ix0;
            let ih = iy1 - iy0;
            if iw <= 0 || ih <= 0 {
                return None;
            }
            Some(ClippedPlacement {
                screen_origin: [ox_i32, oy_i32],
                local_clip: [
                    i32::try_from(ix0 - ox).ok()?,
                    i32::try_from(iy0 - oy).ok()?,
                    i32::try_from(iw).ok()?,
                    i32::try_from(ih).ok()?,
                ],
            })
        }
    }
}

#[must_use]
pub fn format_slot_pill_text(ordinal: u8, pill: &PillVisual) -> String {
    if pill.locked {
        return REDACTED_MASK.to_owned();
    }
    let ord = ordinal.clamp(1, HARD_MAX_SLOTS as u8);
    format!("#{ord} {}", pill.text)
}

#[must_use]
pub fn sanitize_badge(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    let cleaned: String = s
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_BADGE_CHARS)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn sanitize_thinking_base(raw: Option<&str>) -> String {
    let Some(clean) = sanitize_badge(raw) else {
        return DEFAULT_THINKING_LABEL.to_owned();
    };
    let stripped = clean.trim_end_matches('.').trim();
    if stripped.is_empty() {
        return DEFAULT_THINKING_LABEL.to_owned();
    }
    let max_base = MAX_BADGE_CHARS.saturating_sub(3);
    let capped: String = stripped.chars().take(max_base).collect();
    let final_base = capped.trim_end();
    if final_base.is_empty() {
        DEFAULT_THINKING_LABEL.to_owned()
    } else {
        final_base.to_owned()
    }
}
