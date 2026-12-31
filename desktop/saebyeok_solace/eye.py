# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Perception module (`eye.py`): multi-monitor discovery, bounded AT-SPI2 harvesting,
prompt-injection sanitization, X11 capture, and perceptual static-screen suppression.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess
import time
from typing import Any

from . import APP_ID
from .models import (
    ElementRef,
    MonitorRect,
    SOLACE_MAX_ELEMENTS,
    SOLACE_MAX_LABEL_CHARS,
    SOLACE_MAX_MONITORS,
    SOLACE_REDACTED_MASK,
    point_in_monitor_union,
    point_in_rect,
)

# xrandr output line matching e.g.:
#   DP-4 connected 1080x1920+0+0 left (normal left inverted right x axis y axis)
#   HDMI-0 connected primary 1920x1080+1080+0 (normal left inverted right x axis y axis)
_XRANDR_CONN_RE = re.compile(
    r"^(?P<name>\S+)\s+connected\s+(?:(?P<primary>primary)\s+)?(?P<w>\d+)x(?P<h>\d+)\+(?P<x>-?\d+)\+(?P<y>-?\d+)"
)

_BIDI_CODEPOINTS: frozenset[int] = frozenset(
    list(range(0x202A, 0x202F))
    + list(range(0x2066, 0x206A))
    + [0x200E, 0x200F, 0x061C]
)

_FENCE_TAG_RE = re.compile(
    r"(?:</?(?:tool_call|untrusted_screen_state|system|user|assistant|think)>|<\|/?(?:tool_call|im_start|im_end|endoftext)\|>|<[^>]*>|[<>])",
    re.IGNORECASE,
)

_UNTRUSTED_SURFACE_KEYWORDS: tuple[str, ...] = (
    "firefox",
    "chrome",
    "chromium",
    "brave",
    "edge",
    "thunderbird",
    "evolution",
    "slack",
    "discord",
    "telegram",
    "code",
    "evince",
    "okular",
    "libreoffice",
)

_INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "push button",
        "toggle button",
        "check box",
        "radio button",
        "menu item",
        "combo box",
        "text",
        "entry",
        "password text",
        "password-text",
        "link",
        "page tab",
        "list item",
        "table cell",
        "slider",
        "spin button",
        "icon",
    }
)

_SOLACE_SELF_TOKENS: tuple[str, ...] = (
    APP_ID.lower(),
    "daehan-solace",
    "daehan solace",
)


def parse_xrandr_output(text: str) -> list[MonitorRect]:
    """Parse `xrandr --query` stdout into active MonitorRects."""
    monitors: list[MonitorRect] = []
    for raw_line in text.splitlines():
        m = _XRANDR_CONN_RE.match(raw_line.strip())
        if not m:
            continue
        w = int(m.group("w"))
        h = int(m.group("h"))
        if w <= 0 or h <= 0:
            continue
        monitors.append(
            MonitorRect(
                name=m.group("name"),
                x=int(m.group("x")),
                y=int(m.group("y")),
                width=w,
                height=h,
                is_primary=bool(m.group("primary")),
            )
        )
        if len(monitors) >= SOLACE_MAX_MONITORS:
            break
    return monitors


def discover_monitors(sim: bool = False) -> list[MonitorRect]:
    """Discover multi-monitor geometry via `xrandr --query` -> Gdk.Display -> daehan-4070s fallback."""
    if sim:
        return MonitorRect.daehan_4070s_dual()

    try:
        res = subprocess.run(
            ["xrandr", "--query"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            parsed = parse_xrandr_output(res.stdout)
            if parsed:
                return parsed
    except (OSError, subprocess.SubprocessError):
        pass

    # Gdk.Display fallback (works inside an active GTK4 process without touching Gtk3)
    try:
        import gi  # type: ignore[import-not-found]
        from gi.repository import Gdk  # type: ignore[import-not-found]

        display = Gdk.Display.get_default()
        if display is not None:
            mons: list[MonitorRect] = []
            if hasattr(display, "get_monitors"):  # GTK4 GListModel
                model = display.get_monitors()
                for idx in range(min(model.get_n_items(), SOLACE_MAX_MONITORS)):
                    mon = model.get_item(idx)
                    geom = mon.get_geometry()
                    name = mon.get_connector() or f"monitor-{idx}"
                    mons.append(
                        MonitorRect(
                            name=str(name),
                            x=int(geom.x),
                            y=int(geom.y),
                            width=int(geom.width),
                            height=int(geom.height),
                            is_primary=(idx == 0),
                        )
                    )
            if mons:
                return mons
    except Exception:
        pass

    return MonitorRect.daehan_4070s_dual()


def sanitize_atspi_text(raw: str, max_chars: int = SOLACE_MAX_LABEL_CHARS) -> tuple[str, bool]:
    """Strip control chars, Unicode Bidi overrides, and XML/ChatML fence tags.

    Returns (cleaned_text, injection_or_control_detected).
    """
    detected = False
    chars: list[str] = []
    for ch in raw:
        cp = ord(ch)
        if (cp < 0x20 and cp != 0x20) or cp == 0x7F or (0x80 <= cp <= 0x9F) or cp in _BIDI_CODEPOINTS:
            detected = True
            continue
        chars.append(ch)
    no_ctrl = "".join(chars)
    stripped, sub_count = _FENCE_TAG_RE.subn("", no_ctrl)
    if sub_count > 0:
        detected = True
    cleaned = " ".join(stripped.split())[:max_chars].strip()
    return (cleaned, detected)


def _is_untrusted_app(app_name: str) -> bool:
    low = app_name.lower()
    return any(tok in low for tok in _UNTRUSTED_SURFACE_KEYWORDS)


def _is_solace_self(app_name: str, label: str) -> bool:
    low_app = app_name.lower()
    low_lbl = label.lower()
    return any(tok in low_app or tok in low_lbl for tok in _SOLACE_SELF_TOKENS)


def synthetic_sim_elements() -> list[ElementRef]:
    """Deterministic AT-SPI2 fixtures spanning DP-4 (portrait) and HDMI-0 (primary landscape)."""
    return [
        ElementRef(
            mark_id=1,
            app_name="gnome-control-center",
            role="push button",
            label="디스플레이 해상도",
            bounds=(1480, 320, 220, 44),
            focused=True,
            enabled=True,
            is_password=False,
            tainted=False,
        ),
        ElementRef(
            mark_id=2,
            app_name="org.gnome.Nautilus",
            role="push button",
            label="문서 폴더 열기",
            bounds=(1240, 220, 180, 40),
            focused=False,
            enabled=True,
            is_password=False,
            tainted=False,
        ),
        ElementRef(
            mark_id=3,
            app_name="firefox",
            role="text",
            label="주소 검색창",
            bounds=(240, 120, 560, 38),
            focused=False,
            enabled=True,
            is_password=False,
            tainted=True,
        ),
        ElementRef(
            mark_id=4,
            app_name="org.gnome.Settings",
            role="password text",
            label="super-secret-should-be-masked",
            bounds=(1520, 520, 240, 36),
            focused=False,
            enabled=True,
            is_password=True,
            tainted=False,
        ),
    ]


def harvest_atspi_elements(
    monitors: list[MonitorRect],
    solace_window_bounds: tuple[int, int, int, int] | None = None,
    max_elements: int = SOLACE_MAX_ELEMENTS,
    max_nodes: int = 512,
    timeout_ms: float = 250.0,
    sim: bool = False,
) -> tuple[list[ElementRef], bool]:
    """Harvest bounded interactive AT-SPI2 widgets across active monitors.

    Returns `(elements, atspi_bus_available)`.
    """
    if sim:
        elems = [
            e
            for e in synthetic_sim_elements()
            if point_in_monitor_union(monitors, *e.center_px())
            and not point_in_rect(solace_window_bounds, *e.center_px())
        ]
        for idx, e in enumerate(elems[:max_elements], start=1):
            e.mark_id = idx
        return (elems[:max_elements], True)

    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi  # type: ignore[import-not-found]
    except Exception:
        return ([], False)

    deadline = time.monotonic() + max(0.005, timeout_ms / 1000.0)
    visited = 0
    cap = max(1, min(SOLACE_MAX_ELEMENTS, int(max_elements)))
    collected: list[ElementRef] = []

    try:
        desktop = Atspi.get_desktop(0)
    except Exception:
        return ([], False)

    if desktop is None:
        return ([], False)

    stack: list[tuple[Any, str, int]] = []
    try:
        app_count = min(desktop.get_child_count(), 32)
        for i in range(app_count):
            app = desktop.get_child_at_index(i)
            if app is None:
                continue
            app_name_raw = app.get_name() or ""
            app_name, _ = sanitize_atspi_text(app_name_raw, SOLACE_MAX_LABEL_CHARS)
            if _is_solace_self(app_name, ""):
                continue
            stack.append((app, app_name, 0))
    except Exception:
        return ([], True)

    while stack and visited < max_nodes and len(collected) < cap:
        if time.monotonic() >= deadline:
            break
        node, app_name, depth = stack.pop()
        visited += 1
        if depth > 14:
            continue

        try:
            role_raw = (node.get_role_name() or "").strip().lower()
            role_clean, role_inj = sanitize_atspi_text(role_raw, 32)
            is_password = "password" in role_clean
            name_raw = node.get_name() or ""
            label_clean, lbl_inj = sanitize_atspi_text(name_raw, SOLACE_MAX_LABEL_CHARS)
            if _is_solace_self(app_name, label_clean):
                continue

            if role_clean in _INTERACTIVE_ROLES or is_password:
                comp = node.get_component_iface() if hasattr(node, "get_component_iface") else None
                if comp is not None:
                    ext = comp.get_extents(Atspi.CoordType.SCREEN)
                    bx, by, bw, bh = int(ext.x), int(ext.y), int(ext.width), int(ext.height)
                    cx, cy = bx + bw // 2, by + bh // 2
                    if bw > 2 and bh > 2 and point_in_monitor_union(monitors, cx, cy):
                        if not point_in_rect(solace_window_bounds, cx, cy):
                            state_set = node.get_state_set()
                            focused = bool(state_set.contains(Atspi.StateType.FOCUSED)) if state_set else False
                            enabled = bool(state_set.contains(Atspi.StateType.ENABLED)) if state_set else True
                            tainted = role_inj or lbl_inj or _is_untrusted_app(app_name)
                            collected.append(
                                ElementRef(
                                    mark_id=len(collected) + 1,
                                    app_name=app_name,
                                    role=role_clean,
                                    label=SOLACE_REDACTED_MASK if is_password else (label_clean or role_clean),
                                    bounds=(bx, by, bw, bh),
                                    focused=focused,
                                    enabled=enabled,
                                    is_password=is_password,
                                    tainted=tainted,
                                )
                            )

            child_count = min(node.get_child_count(), 48)
            for idx in range(child_count - 1, -1, -1):
                child = node.get_child_at_index(idx)
                if child is not None:
                    stack.append((child, app_name, depth + 1))
        except Exception:
            continue

    return (collected, True)


# ---------------------------------------------------------------------------
# Perceptual Downsampled Frame-Hash Static-Screen Suppression
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PerceptualFrameSignature:
    dhash64: int
    luma_grid: tuple[int, ...]  # 8x8 downsampled 0..255 luma values


def compute_perceptual_signature(
    pixel_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    channels: int = 4,
) -> PerceptualFrameSignature:
    """Compute 64-bit difference hash (dHash) + 8x8 downsampled luma grid using pure Python stdlib."""
    if width <= 0 or height <= 0 or channels < 1:
        return PerceptualFrameSignature(dhash64=0, luma_grid=(0,) * 64)
    expected_min = width * height * channels
    buf = memoryview(pixel_bytes)
    if len(buf) < expected_min:
        raise ValueError(f"Frame buffer too small: {len(buf)} < {expected_min}")

    # Sample 9x8 grid (9 cols for 8 horizontal differences per row -> 64-bit dHash)
    cols = 9
    rows = 8
    grid_9x8: list[int] = []
    for r in range(rows):
        sy = min(height - 1, (r * height) // rows)
        row_off = sy * width * channels
        for c in range(cols):
            sx = min(width - 1, (c * width) // cols)
            off = row_off + sx * channels
            if channels >= 3:
                # BT.601 integer luma approximation
                luma = (77 * buf[off] + 150 * buf[off + 1] + 29 * buf[off + 2]) >> 8
            else:
                luma = int(buf[off])
            grid_9x8.append(luma)

    dhash = 0
    luma_8x8: list[int] = []
    bit = 0
    for r in range(rows):
        base = r * cols
        for c in range(8):
            left = grid_9x8[base + c]
            right = grid_9x8[base + c + 1]
            luma_8x8.append(left)
            if left > right:
                dhash |= 1 << bit
            bit += 1
    return PerceptualFrameSignature(dhash64=dhash, luma_grid=tuple(luma_8x8))


class FrameChangeDetector:
    """Static-screen suppression gate: 0 spurious changes on identical/static frames."""

    def __init__(self, hamming_threshold: int = 2, mean_luma_delta_threshold: float = 1.5) -> None:
        self._hamming_threshold = max(1, int(hamming_threshold))
        self._mean_luma_delta_threshold = max(0.1, float(mean_luma_delta_threshold))
        self._last_sig: PerceptualFrameSignature | None = None

    def reset(self) -> None:
        self._last_sig = None

    def has_changed(
        self,
        pixel_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        channels: int = 4,
    ) -> bool:
        sig = compute_perceptual_signature(pixel_bytes, width, height, channels)
        if self._last_sig is None:
            self._last_sig = sig
            return True
        prev = self._last_sig
        hamming = (sig.dhash64 ^ prev.dhash64).bit_count()
        mean_diff = sum(abs(a - b) for a, b in zip(sig.luma_grid, prev.luma_grid)) / float(len(sig.luma_grid))
        changed = (hamming >= self._hamming_threshold) or (mean_diff >= self._mean_luma_delta_threshold)
        if changed:
            self._last_sig = sig
        return changed


def capture_x11_root_frame(sim: bool = False) -> tuple[bytes, int, int, int] | None:
    """Capture X11 root screenshot via Gdk.pixbuf_get_from_window (or synthetic frame in --sim)."""
    if sim:
        # Deterministic 32x18 synthetic RGBA frame (Obsidian Lacquer #0B0E11)
        w, h = 32, 18
        frame = bytes([0x0B, 0x0E, 0x11, 0xFF]) * (w * h)
        return (frame, w, h, 4)

    try:
        import gi  # type: ignore[import-not-found]
        from gi.repository import Gdk  # type: ignore[import-not-found]

        if hasattr(Gdk, "get_default_root_window") and hasattr(Gdk, "pixbuf_get_from_window"):
            root = Gdk.get_default_root_window()
            if root is not None:
                w = int(root.get_width())
                h = int(root.get_height())
                pb = Gdk.pixbuf_get_from_window(root, 0, 0, w, h)
                if pb is not None:
                    return (
                        pb.get_pixels(),
                        int(pb.get_width()),
                        int(pb.get_height()),
                        int(pb.get_n_channels()),
                    )
    except Exception:
        pass
    return None
