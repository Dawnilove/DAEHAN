# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Domain models, constants, coordinate union guards, and DESIGN.md tokens for DAEHAN Solace."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any

from . import REDACTED_MASK

# ---------------------------------------------------------------------------
# Layer-1 Contract Limits (mirroring crates/daehan-contract/src/solace.rs)
# ---------------------------------------------------------------------------
SOLACE_MAX_MONITORS: int = 8
SOLACE_MAX_ELEMENTS: int = 64
SOLACE_MAX_PLAN_STEPS: int = 16
SOLACE_MAX_BOUNDED_OPS: int = 64
SOLACE_MAX_GOAL_BYTES: int = 4096
SOLACE_MAX_LABEL_CHARS: int = 64
SOLACE_MAX_TYPE_TEXT_CHARS: int = 512
SOLACE_MAX_KEY_MODIFIERS: int = 4
SOLACE_MAX_SCROLL_DELTA: int = 12
SOLACE_MAX_ACTOR_ID_LEN: int = 24
SOLACE_COORD_MAX_PX: int = 16_384
SOLACE_APPROVAL_TTL_MS: int = 60_000
SOLACE_REDACTED_MASK: str = REDACTED_MASK

# Linux input-event-codes.h keycode invariants
FORBIDDEN_LINUX_KEYCODES: frozenset[int] = frozenset({99, 116, 142})  # SYSRQ, POWER, SLEEP
ALLOWED_MODIFIER_KEYCODES: frozenset[int] = frozenset({29, 97, 42, 54, 56, 100, 125, 126})

_ACTOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")

# ---------------------------------------------------------------------------
# Visual SSOT (DESIGN.md — DAEHAN-Najeon Obsidian Lacquer & Jade Najeon)
# ---------------------------------------------------------------------------
BG_0 = "#0B0E11"
BG_1 = "#13181E"
BG_2 = "#1B232C"
SQUIRCLE_BG = "#141A21"
SQUIRCLE_RIM = "#2A3B45"
FG_1 = "#E6F2EE"
FG_2 = "#9AB0AC"
BORDER_HAIRLINE = "#26323D"
BORDER_INTERACTIVE = "#4A5D6E"
ACCENT_JADE = "#3EC9B0"
ACCENT_JADE_DEEP = "#2A9D8F"
ACCENT_FG = "#0B0E11"  # Mandatory dark ink on jade/gold/warn/err (B-01)
ACCENT_GOLD = "#C9B27C"
STATUS_OK = "#3EC9B0"
STATUS_WARN = "#E0B866"
STATUS_ERR = "#E26D67"
STATUS_STALE = "#7E919B"

NAJEON_COLORS: dict[str, str] = {
    "bg-0": BG_0,
    "bg-1": BG_1,
    "bg-2": BG_2,
    "squircle-bg": SQUIRCLE_BG,
    "squircle-rim": SQUIRCLE_RIM,
    "fg-1": FG_1,
    "fg-2": FG_2,
    "border-hairline": BORDER_HAIRLINE,
    "border-interactive": BORDER_INTERACTIVE,
    "accent-jade": ACCENT_JADE,
    "accent-jade-deep": ACCENT_JADE_DEEP,
    "accent-fg": ACCENT_FG,
    "accent-gold": ACCENT_GOLD,
    "status-ok": STATUS_OK,
    "status-warn": STATUS_WARN,
    "status-err": STATUS_ERR,
    "status-stale": STATUS_STALE,
}


def hex_to_rgb_float(color_hex: str) -> tuple[float, float, float]:
    """Convert '#RRGGBB' to normalized Cairo RGB tuple in [0.0, 1.0]."""
    raw = color_hex.lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {color_hex!r}")
    return (
        int(raw[0:2], 16) / 255.0,
        int(raw[2:4], 16) / 255.0,
        int(raw[4:6], 16) / 255.0,
    )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class SolaceMode(str, Enum):
    GUIDE_ONLY = "GuideOnly"
    CO_PILOT = "CoPilot"
    AUTONOMOUS = "Autonomous"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceMode":
        if not raw:
            return cls.GUIDE_ONLY
        norm = raw.strip().lower().replace("_", "").replace("-", "")
        if norm in ("copilot", "approve", "approval"):
            return cls.CO_PILOT
        if norm in ("autonomous", "auto"):
            return cls.AUTONOMOUS
        return cls.GUIDE_ONLY

    def label_ko(self) -> str:
        if self is SolaceMode.GUIDE_ONLY:
            return "보기만 (안내)"
        if self is SolaceMode.CO_PILOT:
            return "승인 후 조작"
        return "자율 조작 (즉시 선점)"

    def hud_tag(self) -> str:
        if self is SolaceMode.GUIDE_ONLY:
            return "GUIDE"
        if self is SolaceMode.CO_PILOT:
            return "CO-PILOT"
        return "AUTO"


class MotionProfile(str, Enum):
    NATURAL = "natural"
    FAST = "fast"
    INSTANT = "instant"

    @classmethod
    def from_str(cls, raw: str | None) -> "MotionProfile":
        if not raw:
            return cls.NATURAL
        norm = raw.strip().lower()
        if norm == "fast":
            return cls.FAST
        if norm == "instant":
            return cls.INSTANT
        return cls.NATURAL

    def wire_rust_name(self) -> str:
        if self is MotionProfile.FAST:
            return "Fast"
        if self is MotionProfile.INSTANT:
            return "Instant"
        return "Natural"

    def label_ko(self) -> str:
        if self is MotionProfile.FAST:
            return "빠르게"
        if self is MotionProfile.INSTANT:
            return "즉시"
        return "자연스럽게"


class SolaceRiskTier(str, Enum):
    READ_ONLY = "ReadOnly"
    LOW_GUI = "LowGui"
    SENSITIVE_REQUIRES_APPROVAL = "SensitiveRequiresApproval"
    BLOCKED = "Blocked"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceRiskTier":
        if not raw:
            return cls.READ_ONLY
        norm = raw.strip().lower().replace("_", "").replace("-", "")
        if norm == "lowgui":
            return cls.LOW_GUI
        if norm in ("sensitiverequiresapproval", "sensitive"):
            return cls.SENSITIVE_REQUIRES_APPROVAL
        if norm == "blocked":
            return cls.BLOCKED
        return cls.READ_ONLY


class SolaceSessionState(str, Enum):
    IDLE = "Idle"
    PLANNING = "Planning"
    GUIDING = "Guiding"
    AWAITING_APPROVAL = "AwaitingApproval"
    EXECUTING = "Executing"
    PREEMPTED = "Preempted"
    E_STOP = "EStop"
    ERROR = "Error"

    @classmethod
    def from_str(cls, raw: str | None) -> "SolaceSessionState":
        if not raw:
            return cls.IDLE
        norm = raw.strip().lower().replace("_", "").replace("-", "")
        mapping = {
            "idle": cls.IDLE,
            "planning": cls.PLANNING,
            "guiding": cls.GUIDING,
            "awaitingapproval": cls.AWAITING_APPROVAL,
            "executing": cls.EXECUTING,
            "preempted": cls.PREEMPTED,
            "estop": cls.E_STOP,
            "error": cls.ERROR,
        }
        return mapping.get(norm, cls.IDLE)


class UiState(str, Enum):
    DEFAULT = "Default"
    LOADING = "Loading"
    EMPTY = "Empty"
    ERROR = "Error"
    OVERFLOW = "Overflow"


class SafetyState(str, Enum):
    NORMAL = "Normal"
    DISCONNECTED = "Disconnected"
    PREEMPTED = "Preempted"
    AWAITING_APPROVAL = "AwaitingApproval"
    E_STOP = "EStop"


# ---------------------------------------------------------------------------
# Geometry & Multi-Monitor Union Guards
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MonitorRect:
    name: str
    x: int
    y: int
    width: int
    height: int
    is_primary: bool = False

    @classmethod
    def daehan_4070s_dual(cls) -> list["MonitorRect"]:
        """Canonical daehan-4070s asymmetric dual-monitor fixture (DP-4 portrait + HDMI-0 primary)."""
        return [
            cls(name="DP-4", x=0, y=0, width=1080, height=1920, is_primary=False),
            cls(name="HDMI-0", x=1080, y=0, width=1920, height=1080, is_primary=True),
        ]

    def contains_px(self, px: int, py: int) -> bool:
        if self.width <= 0 or self.height <= 0:
            return False
        return (self.x <= px < self.x + self.width) and (self.y <= py < self.y + self.height)

    def clamp_px(self, px: int, py: int) -> tuple[int, int]:
        max_x = self.x + max(0, self.width - 1)
        max_y = self.y + max(0, self.height - 1)
        return (
            max(self.x, min(max_x, px)),
            max(self.y, min(max_y, py)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "is_primary": self.is_primary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MonitorRect":
        return cls(
            name=str(data.get("name", "unknown")),
            x=int(data.get("x", 0)),
            y=int(data.get("y", 0)),
            width=max(0, int(data.get("width", 0))),
            height=max(0, int(data.get("height", 0))),
            is_primary=bool(data.get("is_primary", False)),
        )


def point_in_monitor_union(monitors: list[MonitorRect], x_px: int, y_px: int) -> bool:
    """Strict actuation coordinate validation: rejects negative, >16384, off-screen, or dead-zone coords."""
    if not monitors:
        return False
    if x_px < 0 or x_px > SOLACE_COORD_MAX_PX or y_px < 0 or y_px > SOLACE_COORD_MAX_PX:
        return False
    return any(m.contains_px(x_px, y_px) for m in monitors)


def clamp_to_monitor_union(
    monitors: list[MonitorRect],
    x_px: int,
    y_px: int,
) -> tuple[int, int, int] | None:
    """Project (x_px, y_px) onto nearest active MonitorRect interior.

    STRICTLY for non-actuating overlay annotations and intermediate glide waypoints.
    Raw coordinates < 0 or > SOLACE_COORD_MAX_PX still return None.
    """
    if not monitors:
        return None
    if x_px < 0 or x_px > SOLACE_COORD_MAX_PX or y_px < 0 or y_px > SOLACE_COORD_MAX_PX:
        return None
    for idx, m in enumerate(monitors):
        if m.contains_px(x_px, y_px):
            return (x_px, y_px, idx)
    best: tuple[int, int, int, int] | None = None
    for idx, m in enumerate(monitors):
        if m.width <= 0 or m.height <= 0:
            continue
        cx, cy = m.clamp_px(x_px, y_px)
        dx = x_px - cx
        dy = y_px - cy
        dist2 = dx * dx + dy * dy
        if best is None or dist2 < best[0]:
            best = (dist2, cx, cy, idx)
    if best is None:
        return None
    return (best[1], best[2], best[3])


def virtual_bounds(monitors: list[MonitorRect]) -> tuple[int, int, int, int]:
    """Return bounding box (min_x, min_y, width, height) covering all monitors."""
    valid = [m for m in monitors if m.width > 0 and m.height > 0]
    if not valid:
        return (0, 0, 1920, 1080)
    min_x = min(m.x for m in valid)
    min_y = min(m.y for m in valid)
    max_x = max(m.x + m.width for m in valid)
    max_y = max(m.y + m.height for m in valid)
    return (min_x, min_y, max(1, max_x - min_x), max(1, max_y - min_y))


def point_in_rect(rect: tuple[int, int, int, int] | list[int] | None, x_px: int, y_px: int) -> bool:
    """Return True if (x_px, y_px) falls inside [x, y, width, height]."""
    if rect is None or len(rect) != 4:
        return False
    rx, ry, rw, rh = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
    if rw <= 0 or rh <= 0:
        return False
    return (rx <= x_px < rx + rw) and (ry <= y_px < ry + rh)


def validate_actor_id(actor_id: str | None) -> str:
    """Validate actor_id in 1..=24 ASCII [A-Za-z0-9_-], defaulting None to 'primary'."""
    if actor_id is None:
        return "primary"
    if not isinstance(actor_id, str) or not _ACTOR_ID_RE.match(actor_id):
        raise ValueError(f"Invalid actor_id: {actor_id!r}")
    return actor_id


def is_valid_keycode(keycode: int) -> bool:
    """Return True iff keycode is a permitted Linux input keycode (1..=248 excluding SYSRQ/POWER/SLEEP)."""
    return 1 <= keycode <= 248 and keycode not in FORBIDDEN_LINUX_KEYCODES


# ---------------------------------------------------------------------------
# Wire & Domain Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ElementRef:
    mark_id: int
    app_name: str
    role: str
    label: str
    bounds: tuple[int, int, int, int]
    focused: bool = False
    enabled: bool = True
    is_password: bool = False
    tainted: bool = False

    def __post_init__(self) -> None:
        self.bounds = (
            int(self.bounds[0]),
            int(self.bounds[1]),
            int(self.bounds[2]),
            int(self.bounds[3]),
        )
        if self.is_password:
            self.label = SOLACE_REDACTED_MASK

    def center_px(self) -> tuple[int, int]:
        x, y, w, h = self.bounds
        return (x + w // 2, y + h // 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mark_id": self.mark_id,
            "app_name": self.app_name,
            "role": self.role,
            "label": SOLACE_REDACTED_MASK if self.is_password else self.label,
            "bounds": list(self.bounds),
            "focused": self.focused,
            "enabled": self.enabled,
            "is_password": self.is_password,
            "tainted": self.tainted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ElementRef":
        raw_bounds = data.get("bounds", [0, 0, 0, 0])
        is_pw = bool(data.get("is_password", False))
        return cls(
            mark_id=int(data.get("mark_id", 0)),
            app_name=str(data.get("app_name", "")),
            role=str(data.get("role", "")),
            label=SOLACE_REDACTED_MASK if is_pw else str(data.get("label", "")),
            bounds=(
                int(raw_bounds[0]),
                int(raw_bounds[1]),
                int(raw_bounds[2]),
                int(raw_bounds[3]),
            ),
            focused=bool(data.get("focused", False)),
            enabled=bool(data.get("enabled", True)),
            is_password=is_pw,
            tainted=bool(data.get("tainted", False)),
        )


@dataclass
class OverlayOp:
    op: str  # "clear_all" | "show_marks" | "spotlight" | "arrow" | "cursor_event"
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.payload)
        out["op"] = self.op
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverlayOp":
        op_raw = str(data.get("op") or data.get("type") or "clear_all")
        norm = op_raw.strip()
        op_map = {
            "ClearAll": "clear_all",
            "clear_all": "clear_all",
            "ShowMarks": "show_marks",
            "show_marks": "show_marks",
            "Spotlight": "spotlight",
            "spotlight": "spotlight",
            "Arrow": "arrow",
            "arrow": "arrow",
            "CursorEvent": "cursor_event",
            "cursor_event": "cursor_event",
        }
        op_name = op_map.get(norm, norm.lower())
        payload = {k: v for k, v in data.items() if k not in ("op", "type")}
        return cls(op=op_name, payload=payload)


@dataclass
class DesktopExecOp:
    op: str  # "PointerMove" | "ButtonClick" | "Click" | "Drag" | "KeyTap" | "KeyCombo" | "TypeText" | "Scroll" | "ReleaseAll"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.params)
        out["op"] = self.op
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DesktopExecOp":
        if "Spinal" in data and isinstance(data["Spinal"], dict):
            return cls.from_dict(data["Spinal"])
        op = str(data.get("op") or data.get("kind") or "ReleaseAll")
        params = {k: v for k, v in data.items() if k not in ("op", "kind")}
        return cls(op=op, params=params)


@dataclass
class ApprovalChallenge:
    session_id: str
    nonce_hex: str
    action_digest_hex: str
    expires_unix_ms: int

    def short_digest(self) -> str:
        return self.action_digest_hex[:8]


@dataclass
class ActionPlan:
    plan_id: str
    session_id: str
    mode: SolaceMode
    motion_profile: MotionProfile
    risk_tier: SolaceRiskTier
    requires_approval: bool
    tainted_context: bool
    assistant_message_ko: str
    intents: list[dict[str, Any]] = field(default_factory=list)
    overlay_ops: list[OverlayOp] = field(default_factory=list)
    bounded_gui_ops: list[dict[str, Any]] = field(default_factory=list)
    desktop_exec_ops: list[DesktopExecOp] = field(default_factory=list)
    plan_sha256_hex: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionPlan":
        return cls(
            plan_id=str(data.get("plan_id", "")),
            session_id=str(data.get("session_id", "")),
            mode=SolaceMode.from_str(str(data.get("mode", "GuideOnly"))),
            motion_profile=MotionProfile.from_str(str(data.get("motion_profile", "natural"))),
            risk_tier=SolaceRiskTier.from_str(str(data.get("risk_tier", "ReadOnly"))),
            requires_approval=bool(data.get("requires_approval", False)),
            tainted_context=bool(data.get("tainted_context", False)),
            assistant_message_ko=str(data.get("assistant_message_ko", "")),
            intents=list(data.get("intents") or []),
            overlay_ops=[OverlayOp.from_dict(x) for x in (data.get("overlay_ops") or []) if isinstance(x, dict)],
            bounded_gui_ops=list(data.get("bounded_gui_ops") or []),
            desktop_exec_ops=[
                DesktopExecOp.from_dict(x) for x in (data.get("desktop_exec_ops") or []) if isinstance(x, dict)
            ],
            plan_sha256_hex=str(data.get("plan_sha256_hex") or data.get("action_digest_hex") or ""),
        )


@dataclass
class PlanRequest:
    session_id: str
    goal: str
    mode: SolaceMode
    motion_profile: MotionProfile
    monitors: list[MonitorRect]
    elements: list[ElementRef]
    solace_window_bounds: tuple[int, int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "goal": self.goal[:SOLACE_MAX_GOAL_BYTES],
            "mode": self.mode.value,
            "motion_profile": self.motion_profile.wire_rust_name(),
            "monitors": [m.to_dict() for m in self.monitors[:SOLACE_MAX_MONITORS]],
            "elements": [e.to_dict() for e in self.elements[:SOLACE_MAX_ELEMENTS]],
        }
        if self.solace_window_bounds is not None:
            payload["solace_window_bounds"] = list(self.solace_window_bounds)
        return payload


@dataclass
class PlanResponse:
    state: SolaceSessionState
    plan: ActionPlan
    approval_nonce_hex: str | None = None
    approval_session_id: str | None = None
    action_digest_hex: str | None = None
    approval_expires_unix_ms: int | None = None
    model_id: str = ""
    elapsed_ms: float = 0.0
    tokens_per_sec: float = 0.0

    def approval_challenge(self) -> ApprovalChallenge | None:
        if (
            self.state is SolaceSessionState.AWAITING_APPROVAL
            and self.approval_nonce_hex
            and self.action_digest_hex
            and self.approval_expires_unix_ms is not None
        ):
            return ApprovalChallenge(
                session_id=self.approval_session_id or self.plan.session_id,
                nonce_hex=self.approval_nonce_hex,
                action_digest_hex=self.action_digest_hex,
                expires_unix_ms=int(self.approval_expires_unix_ms),
            )
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanResponse":
        plan_dict = data.get("plan") if isinstance(data.get("plan"), dict) else data
        return cls(
            state=SolaceSessionState.from_str(str(data.get("state", "Idle"))),
            plan=ActionPlan.from_dict(plan_dict),
            approval_nonce_hex=data.get("approval_nonce_hex"),
            approval_session_id=data.get("approval_session_id"),
            action_digest_hex=data.get("action_digest_hex"),
            approval_expires_unix_ms=(
                int(data["approval_expires_unix_ms"])
                if data.get("approval_expires_unix_ms") is not None
                else None
            ),
            model_id=str(data.get("model_id", "")),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
            tokens_per_sec=float(data.get("tokens_per_sec", 0.0)),
        )


@dataclass
class ApproveRequest:
    session_id: str
    nonce_hex: str
    action_digest_hex: str
    provided_hmac_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "nonce_hex": self.nonce_hex,
            "action_digest_hex": self.action_digest_hex,
            "provided_hmac_hex": self.provided_hmac_hex,
        }


@dataclass
class ApproveResponse:
    state: SolaceSessionState
    plan_id: str
    action_digest_hex: str
    bounded_gui_ops: list[dict[str, Any]] = field(default_factory=list)
    desktop_exec_ops: list[DesktopExecOp] = field(default_factory=list)
    overlay_ops: list[OverlayOp] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApproveResponse":
        return cls(
            state=SolaceSessionState.from_str(str(data.get("state", "Executing"))),
            plan_id=str(data.get("plan_id", "")),
            action_digest_hex=str(data.get("action_digest_hex", "")),
            bounded_gui_ops=list(data.get("bounded_gui_ops") or []),
            desktop_exec_ops=[
                DesktopExecOp.from_dict(x) for x in (data.get("desktop_exec_ops") or []) if isinstance(x, dict)
            ],
            overlay_ops=[OverlayOp.from_dict(x) for x in (data.get("overlay_ops") or []) if isinstance(x, dict)],
        )


@dataclass
class SolaceStatus:
    connected: bool
    state: SolaceSessionState = SolaceSessionState.IDLE
    mode: SolaceMode = SolaceMode.GUIDE_ONLY
    motion_profile: MotionProfile = MotionProfile.NATURAL
    effective_motion_profile: MotionProfile = MotionProfile.NATURAL
    human_yield_remaining_ms: int = 0
    model_id: str = "Qwen4-35B-A3B"
    backend_kind: str = "offline"
    vram_free_pct: float | None = None
    tokens_per_sec: float | None = None
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SolaceStatus":
        return cls(
            connected=True,
            state=SolaceSessionState.from_str(str(data.get("state", "Idle"))),
            mode=SolaceMode.from_str(str(data.get("mode", "GuideOnly"))),
            motion_profile=MotionProfile.from_str(str(data.get("motion_profile", "natural"))),
            effective_motion_profile=MotionProfile.from_str(
                str(data.get("effective_motion_profile", data.get("motion_profile", "natural")))
            ),
            human_yield_remaining_ms=int(data.get("human_yield_remaining_ms", 0)),
            model_id=str(data.get("model_id", "Qwen4-35B-A3B")),
            backend_kind=str(data.get("backend_kind", "local")),
            vram_free_pct=(
                float(data["vram_free_pct"]) if data.get("vram_free_pct") is not None else None
            ),
            tokens_per_sec=(
                float(data["tokens_per_sec"]) if data.get("tokens_per_sec") is not None else None
            ),
        )
