# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""DAEHAN Solace (撫民) GTK4 Desktop Companion styled strictly in DESIGN.md
Obsidian Lacquer & Jade Najeon.

CRITICAL ISOLATION INVARIANT:
- Imports ONLY `Gtk 4.0` (lazily inside GTK4 entrypoints; NEVER `Gtk 3.0`).
- NEVER exports or relies on `GTK_THEME`.
- `SolaceAppController` and `NAJEON_GTK4_CSS` are pure Python and unit-testable headlessly.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from typing import Any, Callable
import uuid

from . import APP_ID, APP_SUBTITLE, APP_TITLE, DEFAULT_BRIDGE_URL, DEFAULT_HMAC_KEY_PATH
from .actuator import ActuationReport, SolaceActuator
from .client import (
    SolaceBridgeClient,
    inspect_hmac_key_status,
    sign_approval_challenge_from_key_file,
)
from .eye import discover_monitors, harvest_atspi_elements
from .models import (
    ACCENT_FG,
    ACCENT_GOLD,
    ACCENT_JADE,
    ACCENT_JADE_DEEP,
    BG_0,
    BG_1,
    BG_2,
    BORDER_HAIRLINE,
    BORDER_INTERACTIVE,
    FG_1,
    FG_2,
    STATUS_ERR,
    STATUS_OK,
    STATUS_STALE,
    STATUS_WARN,
    ApprovalChallenge,
    ElementRef,
    MonitorRect,
    MotionProfile,
    PlanRequest,
    PlanResponse,
    SafetyState,
    SolaceMode,
    SolaceSessionState,
    SolaceStatus,
    UiState,
)
from .overlay import OverlayController
from .pointer_motion import DEFAULT_YIELD_COOLDOWN_MS, HumanPointerGuard
from .voice import PipeWireVoicePipeline

# ---------------------------------------------------------------------------
# DESIGN.md Obsidian Lacquer & Jade Najeon GTK4 Stylesheet
# - Mandatory #0B0E11 dark ink on #3EC9B0 / #C9B27C / #E0B866 / #E26D67 (B-01)
# - Scoped `font-feature-settings: "tnum" 1` ONLY on `.numeric` (M-05)
# - ZERO purple/magenta gradients, ZERO neon glows, ZERO emoji icons
# ---------------------------------------------------------------------------
NAJEON_GTK4_CSS: str = f"""
window.solace-window {{
    background-color: {BG_0};
    color: {FG_1};
    font-family: "Noto Sans CJK KR", "Ubuntu Sans", "Cantarell", sans-serif;
}}

headerbar.solace-header {{
    background-color: {BG_2};
    color: {FG_1};
    border-bottom: 1px solid {BORDER_HAIRLINE};
    box-shadow: none;
    padding: 6px 10px;
}}

.solace-title {{
    color: {FG_1};
    font-weight: 700;
    font-size: 14px;
}}

.solace-hanja-badge {{
    background-color: {BG_1};
    color: {ACCENT_GOLD};
    border: 1px solid {ACCENT_GOLD};
    border-radius: 6px;
    padding: 2px 7px;
    font-weight: 700;
    font-size: 11px;
}}

.solace-telemetry-pill {{
    background-color: {BG_1};
    color: {FG_2};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}

.solace-telemetry-pill.ok {{
    border-color: {STATUS_OK};
    color: {FG_1};
}}

.solace-telemetry-pill.stale {{
    border-color: {STATUS_STALE};
    color: {STATUS_STALE};
}}

.numeric {{
    font-family: "JetBrains Mono", "Ubuntu Mono", monospace;
    font-feature-settings: "tnum" 1;
}}

.solace-card {{
    background-color: {BG_1};
    color: {FG_1};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 10px;
    padding: 12px;
}}

.solace-card.state-warn {{
    border-color: {STATUS_WARN};
}}

.solace-card.state-err {{
    border-color: {STATUS_ERR};
}}

.solace-card.state-stale {{
    border-color: {STATUS_STALE};
}}

.solace-muted {{
    color: {FG_2};
    font-size: 12px;
}}

.solace-section-label {{
    color: {FG_2};
    font-size: 11px;
    font-weight: 700;
}}

button.solace-seg {{
    background-color: {BG_1};
    color: {FG_1};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    transition: background-color 120ms ease-out, border-color 120ms ease-out;
}}

button.solace-seg:hover {{
    background-color: {BG_2};
}}

button.solace-seg:focus-visible,
button.solace-btn:focus-visible,
entry.solace-entry:focus-visible {{
    outline: 2px solid {ACCENT_JADE};
    outline-offset: 1px;
}}

button.solace-seg.active {{
    background-color: {ACCENT_JADE};
    color: {ACCENT_FG};
    border-color: {ACCENT_JADE};
    font-weight: 700;
}}

button.solace-primary {{
    background-color: {ACCENT_JADE};
    color: {ACCENT_FG};
    border: 1px solid {ACCENT_JADE};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 700;
}}

button.solace-primary:hover {{
    background-color: {ACCENT_JADE_DEEP};
    color: {ACCENT_FG};
}}

button.solace-estop {{
    background-color: {STATUS_ERR};
    color: {ACCENT_FG};
    border: 1px solid {STATUS_ERR};
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 700;
}}

button.solace-secondary {{
    background-color: {BG_2};
    color: {FG_1};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 6px;
    padding: 6px 10px;
}}

.solace-badge-warn {{
    background-color: {STATUS_WARN};
    color: {ACCENT_FG};
    border-radius: 6px;
    padding: 2px 8px;
    font-weight: 700;
    font-size: 11px;
}}

.solace-badge-err {{
    background-color: {STATUS_ERR};
    color: {ACCENT_FG};
    border-radius: 6px;
    padding: 2px 8px;
    font-weight: 700;
    font-size: 11px;
}}

.solace-badge-ok {{
    background-color: {STATUS_OK};
    color: {ACCENT_FG};
    border-radius: 6px;
    padding: 2px 8px;
    font-weight: 700;
    font-size: 11px;
}}

.solace-error-text {{
    color: {STATUS_ERR};
    font-size: 12px;
    font-weight: 600;
}}

entry.solace-entry {{
    background-color: {BG_0};
    color: {FG_1};
    border: 1px solid {BORDER_INTERACTIVE};
    border-radius: 6px;
    padding: 7px 10px;
}}

progressbar.solace-progress trough {{
    background-color: {BG_0};
    border-radius: 4px;
    min-height: 4px;
}}

progressbar.solace-progress progress {{
    background-image: linear-gradient(90deg, {ACCENT_JADE_DEEP}, {ACCENT_JADE} 78%, {ACCENT_GOLD});
    border-radius: 4px;
    min-height: 4px;
}}

.solace-yield-strip {{
    background-color: {BG_1};
    color: {FG_2};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 11px;
}}

.solace-log-row {{
    color: {FG_2};
    font-size: 11px;
    padding: 2px 4px;
}}

expander.solace-advanced title {{
    background-color: {BG_2};
    color: {FG_1};
    border-radius: 6px;
    padding: 6px 8px;
}}
"""


@dataclass
class ActivityLogEntry:
    timestamp: str
    message_ko: str


class SolaceAppController:
    """Headless-testable controller owning Solace UI states, safety states, and
    human-click-only operator HMAC approval signing.
    """

    MAX_LOG_ROWS: int = 50

    def __init__(
        self,
        bridge_url: str = DEFAULT_BRIDGE_URL,
        hmac_key_file: str | Path = DEFAULT_HMAC_KEY_PATH,
        sim: bool = False,
        client: SolaceBridgeClient | None = None,
        overlay: OverlayController | None = None,
        actuator: SolaceActuator | None = None,
        voice: PipeWireVoicePipeline | None = None,
    ) -> None:
        self.sim = bool(sim)
        self.session_id: str = f"solace-{uuid.uuid4().hex[:10]}"
        self.hmac_key_file: Path = Path(os.path.expanduser(str(hmac_key_file)))
        self.client: SolaceBridgeClient = client if client is not None else SolaceBridgeClient(bridge_url)
        self.monitors: list[MonitorRect] = discover_monitors(sim=self.sim)
        self.guard: HumanPointerGuard = HumanPointerGuard()
        self.overlay: OverlayController = overlay if overlay is not None else OverlayController(self.monitors, sim=self.sim)
        self.actuator: SolaceActuator = (
            actuator
            if actuator is not None
            else SolaceActuator(
                monitors=self.monitors,
                guard=self.guard,
                overlay=self.overlay,
                sim=self.sim,
                on_preempt=self.on_physical_preemption,
            )
        )
        self.voice: PipeWireVoicePipeline = voice if voice is not None else PipeWireVoicePipeline()

        self.mode: SolaceMode = SolaceMode.GUIDE_ONLY
        self.motion_profile: MotionProfile = MotionProfile.NATURAL
        self.ui_state: UiState = UiState.DEFAULT
        self.safety_state: SafetyState = SafetyState.DISCONNECTED
        self.status_headline_ko: str = "준비 완료 · 원하는 작업을 입력하면 화면을 안내합니다."
        self.status_detail_ko: str = "기본값은 보기만 (안내) 모드이며 OS 입력 조작이 차단됩니다."
        self.last_status: SolaceStatus = SolaceStatus(connected=False)
        self.pending_challenge: ApprovalChallenge | None = None
        self.pending_plan_response: PlanResponse | None = None
        self.last_elements: list[ElementRef] = []
        self.marks_visible: bool = False
        self.hybrid_backend_enabled: bool = False
        self.logs: deque[ActivityLogEntry] = deque(maxlen=self.MAX_LOG_ROWS)

    def append_log(self, message_ko: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.logs.append(ActivityLogEntry(timestamp=ts, message_ko=message_ko))

    def set_mode(self, mode: SolaceMode) -> None:
        self.mode = mode
        self.overlay.set_hud(mode.hud_tag(), visible=self.marks_visible)
        self.append_log(f"모드 전환: {mode.label_ko()}")

    def set_motion_profile(self, profile: MotionProfile) -> None:
        self.motion_profile = profile
        self.append_log(f"포인터 속도 변경: {profile.label_ko()}")

    def set_holdoff_cooldown_ms(self, cooldown_ms: int) -> None:
        self.guard.set_yield_cooldown_ms(cooldown_ms)
        self.append_log(f"사람 입력 양보 대기 시간: {self.guard.yield_cooldown_ms} ms")

    def refresh_status(self) -> SolaceStatus:
        st = self.client.get_status()
        self.last_status = st
        if not st.connected:
            self.safety_state = SafetyState.DISCONNECTED
            self.status_headline_ko = "브리지 연결 안 됨 · 로컬 화면 점검만 가능"
            self.status_detail_ko = st.error or "daehanctl serve-openai가 127.0.0.1에서 실행 중인지 확인하십시오."
        else:
            if self.safety_state is SafetyState.DISCONNECTED:
                self.safety_state = SafetyState.NORMAL
                self.status_headline_ko = "브리지 연결됨 · 작업 입력 대기 중"
        return st

    def telemetry_pill_text(self) -> str:
        st = self.last_status
        if not st.connected:
            return "브리지 오프라인 · 로컬 대기"
        parts = [st.model_id or "Qwen4-35B-A3B"]
        if st.tokens_per_sec is not None:
            parts.append(f"{st.tokens_per_sec:.1f} tok/s")
        if st.vram_free_pct is not None:
            parts.append(f"VRAM {st.vram_free_pct:.1f}% 여유")
        else:
            parts.append("VRAM 여유")
        return " · ".join(parts)

    def human_yield_status_text(self) -> str:
        cd = self.guard.remaining_cooldown_ms()
        couse = self.guard.co_use_remaining_ms()
        if cd > 0:
            return f"사람 입력 감지 양보 중 ({cd / 1000.0:.1f}초 남음) · 동시작업 즉시전환 활성"
        if couse > 0:
            return f"동시작업 즉시전환 활성 ({couse / 1000.0:.1f}초 남음) · 사람 입력 시 2.5초 양보"
        return "사람 입력 감지 시 2.5초 양보 · 15초 동시작업 즉시전환"

    def toggle_marks(self, solace_window_bounds: tuple[int, int, int, int] | None = None) -> list[ElementRef]:
        self.marks_visible = not self.marks_visible
        if not self.marks_visible:
            self.overlay.clear_all()
            self.append_log("화면 번호 표시 [1..N] 숨김")
            return []
        self.monitors = discover_monitors(sim=self.sim)
        elems, _bus_ok = harvest_atspi_elements(
            self.monitors,
            solace_window_bounds=solace_window_bounds,
            sim=self.sim,
        )
        self.last_elements = elems
        if not elems:
            self.ui_state = UiState.EMPTY
            self.status_headline_ko = "감지된 조작 가능 요소 없음"
            self.status_detail_ko = "현재 화면에서 접근성(AT-SPI2) 요소를 찾지 못했습니다."
            self.marks_visible = False
            return []
        self.overlay.set_monitors(self.monitors)
        self.overlay.set_hud(self.mode.hud_tag(), visible=True)
        self.overlay.show_marks(elems)
        self.ui_state = UiState.DEFAULT
        self.append_log(f"번호 표시 [1..{len(elems)}] 활성화")
        return elems

    def submit_goal(
        self,
        goal: str,
        solace_window_bounds: tuple[int, int, int, int] | None = None,
    ) -> PlanResponse | None:
        clean_goal = goal.strip()
        if not clean_goal:
            return None
        self.ui_state = UiState.LOADING
        self.status_headline_ko = "화면 요소 분석 및 계획 수립 중..."
        self.status_detail_ko = clean_goal
        self.pending_challenge = None
        self.pending_plan_response = None

        self.monitors = discover_monitors(sim=self.sim)
        elems, _ = harvest_atspi_elements(
            self.monitors,
            solace_window_bounds=solace_window_bounds,
            sim=self.sim,
        )
        self.last_elements = elems
        self.actuator.set_solace_window_bounds(solace_window_bounds)

        req = PlanRequest(
            session_id=self.session_id,
            goal=clean_goal,
            mode=self.mode,
            motion_profile=self.guard.effective_profile(self.motion_profile),
            monitors=self.monitors,
            elements=elems,
            solace_window_bounds=solace_window_bounds,
        )
        try:
            resp = self.client.post_plan(req)
        except ConnectionError as exc:
            self.safety_state = SafetyState.DISCONNECTED
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "브리지 연결 안 됨 · 로컬 화면 점검만 가능"
            self.status_detail_ko = str(exc)
            self.append_log("계획 요청 실패: 브리지 오프라인")
            return None
        except Exception as exc:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "계획 수립 오류"
            self.status_detail_ko = str(exc)
            self.append_log(f"계획 오류: {str(exc)[:80]}")
            return None

        self.pending_plan_response = resp
        if resp.plan.overlay_ops:
            self.overlay.set_hud(self.mode.hud_tag(), visible=True)
            self.overlay.apply_overlay_ops(resp.plan.overlay_ops)

        challenge = resp.approval_challenge()
        if resp.state is SolaceSessionState.AWAITING_APPROVAL and challenge is not None:
            self.pending_challenge = challenge
            self.safety_state = SafetyState.AWAITING_APPROVAL
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = f"승인 대기 · 해시 {challenge.short_digest()} ({resp.plan.risk_tier.value})"
            self.status_detail_ko = resp.plan.assistant_message_ko or "아래 승인 실행 버튼을 직접 클릭하면 실행됩니다."
            self.append_log(f"승인 대기: {challenge.short_digest()}")
            return resp

        self.safety_state = SafetyState.NORMAL
        msg = resp.plan.assistant_message_ko or "안내가 완료되었습니다."
        self.ui_state = UiState.OVERFLOW if len(msg) > 220 else UiState.DEFAULT
        self.status_headline_ko = "안내 완료" if self.mode is SolaceMode.GUIDE_ONLY else "계획 실행"
        self.status_detail_ko = msg

        if self.mode is not SolaceMode.GUIDE_ONLY and resp.plan.desktop_exec_ops and not resp.plan.requires_approval:
            report = self.actuator.execute_ops(resp.plan.desktop_exec_ops, self.mode, self.motion_profile)
            self._apply_actuation_report(report)
        self.append_log(f"완료 ({resp.elapsed_ms:.0f} ms)")
        return resp

    def approve_pending_on_human_click(
        self,
        is_physical_human_click: bool,
        enforce_0600: bool = True,
    ) -> ActuationReport | None:
        """Read `gate_hmac.key` and approve ONLY when triggered by a physical human click."""
        if not is_physical_human_click:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "비인간/합성 클릭 승인 차단"
            self.status_detail_ko = "승인 실행은 물리적 사용자 클릭으로만 허용됩니다."
            self.append_log("합성 클릭 승인 시도 차단")
            return None

        challenge = self.pending_challenge
        if challenge is None:
            return None

        try:
            approve_req = sign_approval_challenge_from_key_file(
                challenge,
                hmac_key_file=self.hmac_key_file,
                enforce_0600=enforce_0600,
            )
            approve_resp = self.client.post_approve(approve_req)
        except Exception as exc:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "승인 서명/검증 실패"
            self.status_detail_ko = str(exc)
            self.append_log(f"승인 실패: {str(exc)[:80]}")
            return None

        self.pending_challenge = None
        self.safety_state = SafetyState.NORMAL
        if approve_resp.overlay_ops:
            self.overlay.apply_overlay_ops(approve_resp.overlay_ops)

        report = self.actuator.execute_ops(
            approve_resp.desktop_exec_ops,
            mode=self.mode,
            configured_profile=self.motion_profile,
        )
        self._apply_actuation_report(report)
        return report

    def reject_pending(self) -> None:
        """Reject pending plan via `/v1/solace/cancel` (`operator_reject`) WITHOUT reading HMAC key."""
        self.pending_challenge = None
        self.pending_plan_response = None
        self.safety_state = SafetyState.NORMAL
        self.ui_state = UiState.DEFAULT
        self.status_headline_ko = "요청이 거절되었습니다."
        self.status_detail_ko = "계획이 폐기되었으며 키 파일에 접근하지 않았습니다."
        self.overlay.clear_all()
        try:
            self.client.post_cancel(self.session_id, reason="operator_reject")
        except Exception:
            pass
        self.append_log("사용자 거절 (operator_reject)")

    def trigger_estop(self, reason: str = "estop") -> None:
        self.pending_challenge = None
        self.actuator.request_abort(reason=reason)
        self.voice.barge_in()
        self.safety_state = SafetyState.E_STOP
        self.ui_state = UiState.ERROR
        self.status_headline_ko = "비상 중단됨 · 모든 버튼/키 해제 완료"
        self.status_detail_ko = f"즉시 중단 사유: {reason}"
        try:
            self.client.post_cancel(self.session_id, reason=reason)
        except Exception:
            pass
        self.append_log(f"비상 중단 (ReleaseAll · {reason})")

    def trigger_rollback(self) -> dict[str, Any] | None:
        self.pending_challenge = None
        self.actuator.backend.release_all()
        self.overlay.clear_all()
        try:
            res = self.client.post_rollback(self.session_id, reason="user_rollback")
            elapsed = float(res.get("elapsed_ms", 0.0))
            self.safety_state = SafetyState.NORMAL
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = f"되돌리기 완료 ({elapsed:.1f} ms)"
            self.status_detail_ko = "TxJournal 원자적 롤백 및 입력 해제가 완료되었습니다."
            self.append_log(f"되돌리기 완료 ({elapsed:.1f} ms)")
            return res
        except Exception as exc:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "되돌리기 실패"
            self.status_detail_ko = str(exc)
            self.append_log(f"되돌리기 실패: {str(exc)[:80]}")
            return None

    def on_physical_preemption(self, reason: str) -> None:
        self.safety_state = SafetyState.PREEMPTED
        self.status_headline_ko = "사람 입력 감지로 즉시 양보됨"
        self.status_detail_ko = f"사유: {reason} · 2.5초 양보 및 15초 동시작업 즉시전환 적용"
        try:
            self.client.post_cancel(self.session_id, reason=reason)
        except Exception:
            pass
        self.append_log(f"사람 입력 양보 ({reason})")

    def _apply_actuation_report(self, report: ActuationReport) -> None:
        if report.status == "OK":
            self.safety_state = SafetyState.NORMAL
            self.ui_state = UiState.DEFAULT
            self.status_headline_ko = f"실행 완료 ({report.executed_ops}개 동작)"
            for line in report.log_entries:
                self.append_log(line)
        elif report.status == "PREEMPTED":
            self.safety_state = SafetyState.PREEMPTED
            self.status_headline_ko = "사람 입력 감지로 즉시 양보됨"
            self.status_detail_ko = f"사유: {report.preempt_reason or 'human_pointer_yield'}"
        elif report.status.startswith("BLOCKED"):
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "안전 정책에 의해 차단됨"
            self.status_detail_ko = report.error or report.status
            self.append_log(f"차단: {report.error or report.status}")
        else:
            self.ui_state = UiState.ERROR
            self.status_headline_ko = "실행 오류"
            self.status_detail_ko = report.error or "알 수 없는 오류"
            self.append_log(f"오류: {report.error or report.status}")

    def close(self) -> None:
        self.voice.barge_in()
        self.voice.stop_recording()
        self.overlay.close()
        self.actuator.backend.close()


# ---------------------------------------------------------------------------
# GTK4 CSS Validation & Window Runner (Imports Gtk 4.0 ONLY)
# ---------------------------------------------------------------------------
def validate_gtk4_css() -> tuple[bool, list[str]]:
    """Verify `NAJEON_GTK4_CSS` loads with 0 parsing errors when GTK4 is available."""
    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gtk", "4.0")
        from gi.repository import Gtk  # type: ignore[import-not-found]
    except Exception as exc:
        return (False, [f"GTK4 unavailable: {exc}"])

    errors: list[str] = []
    provider = Gtk.CssProvider()

    def _on_err(_prov: Any, section: Any, err: Any) -> None:
        errors.append(f"{section}: {err}")

    provider.connect("parsing-error", _on_err)
    provider.load_from_data(NAJEON_GTK4_CSS.encode("utf-8"))
    return (len(errors) == 0, errors)


def run_gtk4_app(
    bridge_url: str = DEFAULT_BRIDGE_URL,
    hmac_key_file: str | Path = DEFAULT_HMAC_KEY_PATH,
    sim: bool = False,
) -> int:
    """Launch the GTK4 DAEHAN Solace companion window (imports Gtk 4.0 exclusively)."""
    os.environ.pop("GTK_THEME", None)  # DESIGN.md M-05 invariant

    import gi  # type: ignore[import-not-found]

    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, Gio, GLib, Gtk, Pango  # type: ignore[import-not-found]

    controller = SolaceAppController(
        bridge_url=bridge_url,
        hmac_key_file=hmac_key_file,
        sim=sim,
    )

    class SolaceGtk4App(Gtk.Application):
        def __init__(self) -> None:
            super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.FLAGS_NONE)
            self._window: Any = None

        def do_activate(self) -> None:
            if self._window is not None:
                self._window.present()
                return

            provider = Gtk.CssProvider()
            provider.load_from_data(NAJEON_GTK4_CSS.encode("utf-8"))
            display = Gdk.Display.get_default()
            if display is not None:
                Gtk.StyleContext.add_provider_for_display(
                    display,
                    provider,
                    Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
                )

            win = Gtk.ApplicationWindow(application=self)
            win.set_title(f"{APP_TITLE} ({APP_SUBTITLE})")
            win.set_default_size(480, 640)
            win.set_size_request(420, 520)
            win.add_css_class("solace-window")
            self._window = win

            # Headerbar
            hb = Gtk.HeaderBar()
            hb.add_css_class("solace-header")
            title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            svg_path = Path(__file__).resolve().parent.parent / "assets" / "daehan-solace.svg"
            if svg_path.is_file():
                icon_img = Gtk.Image.new_from_file(str(svg_path))
                icon_img.set_pixel_size(24)
                title_box.append(icon_img)
            lbl_title = Gtk.Label(label=APP_TITLE)
            lbl_title.add_css_class("solace-title")
            lbl_hanja = Gtk.Label(label=APP_SUBTITLE)
            lbl_hanja.add_css_class("solace-hanja-badge")
            title_box.append(lbl_title)
            title_box.append(lbl_hanja)
            hb.set_title_widget(title_box)

            telemetry_lbl = Gtk.Label(label=controller.telemetry_pill_text())
            telemetry_lbl.add_css_class("solace-telemetry-pill")
            telemetry_lbl.add_css_class("numeric")
            telemetry_lbl.set_ellipsize(Pango.EllipsizeMode.END)
            telemetry_lbl.set_max_width_chars(30)
            hb.pack_end(telemetry_lbl)
            win.set_titlebar(hb)

            root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            root_box.set_margin_top(12)
            root_box.set_margin_bottom(12)
            root_box.set_margin_start(12)
            root_box.set_margin_end(12)
            win.set_child(root_box)

            # Tier 1: Mode bar
            mode_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            mode_box.set_homogeneous(True)
            mode_buttons: dict[SolaceMode, Any] = {}
            for m in (SolaceMode.GUIDE_ONLY, SolaceMode.CO_PILOT, SolaceMode.AUTONOMOUS):
                btn = Gtk.Button(label=m.label_ko())
                btn.add_css_class("solace-seg")
                mode_buttons[m] = btn
                mode_box.append(btn)
            root_box.append(mode_box)

            # Tier 1: Motion speed bar
            speed_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            speed_lbl = Gtk.Label(label="포인터 속도")
            speed_lbl.add_css_class("solace-section-label")
            speed_box.append(speed_lbl)
            speed_buttons: dict[MotionProfile, Any] = {}
            for p in (MotionProfile.NATURAL, MotionProfile.FAST, MotionProfile.INSTANT):
                btn = Gtk.Button(label=p.label_ko())
                btn.add_css_class("solace-seg")
                btn.set_hexpand(True)
                speed_buttons[p] = btn
                speed_box.append(btn)
            root_box.append(speed_box)

            # Tier 1: Emergency & utility strip
            util_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            btn_estop = Gtk.Button(label="즉시 중단 (Esc×2)")
            btn_estop.add_css_class("solace-estop")
            btn_rollback = Gtk.Button(label="되돌리기 (25 ms)")
            btn_rollback.add_css_class("solace-secondary")
            btn_marks = Gtk.Button(label="번호 표시 [1..N]")
            btn_marks.add_css_class("solace-secondary")
            btn_voice = Gtk.Button(label="음성")
            btn_voice.add_css_class("solace-secondary")
            for b in (btn_estop, btn_rollback, btn_marks, btn_voice):
                util_box.append(b)
            root_box.append(util_box)

            # Tier 1: Command input row
            cmd_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            cmd_entry = Gtk.Entry()
            cmd_entry.add_css_class("solace-entry")
            cmd_entry.set_hexpand(True)
            cmd_entry.set_placeholder_text("무엇을 도와드릴까요? (예: 화면 해상도 설정 위치 안내해 줘)")
            btn_run = Gtk.Button(label="실행")
            btn_run.add_css_class("solace-primary")
            cmd_box.append(cmd_entry)
            cmd_box.append(btn_run)
            root_box.append(cmd_box)

            # Tier 1: Active Status & Approval Card (5 UI + 4 safety states)
            status_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            status_card.add_css_class("solace-card")
            status_head = Gtk.Label(label=controller.status_headline_ko)
            status_head.set_xalign(0.0)
            status_head.set_wrap(True)
            status_scroll = Gtk.ScrolledWindow()
            status_scroll.set_min_content_height(72)
            status_scroll.set_max_content_height(140)
            status_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            status_detail = Gtk.Label(label=controller.status_detail_ko)
            status_detail.add_css_class("solace-muted")
            status_detail.set_xalign(0.0)
            status_detail.set_yalign(0.0)
            status_detail.set_wrap(True)
            status_scroll.set_child(status_detail)

            progress = Gtk.ProgressBar()
            progress.add_css_class("solace-progress")
            progress.set_visible(False)

            # Human-click-only Approval Sub-Bar
            approval_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            approval_digest_lbl = Gtk.Label(label="")
            approval_digest_lbl.add_css_class("solace-badge-warn")
            approval_digest_lbl.add_css_class("numeric")
            btn_approve = Gtk.Button(label="승인 실행")
            btn_approve.add_css_class("solace-primary")
            btn_reject = Gtk.Button(label="거절")
            btn_reject.add_css_class("solace-secondary")
            approval_box.append(approval_digest_lbl)
            approval_box.append(btn_approve)
            approval_box.append(btn_reject)
            approval_box.set_visible(False)

            status_card.append(status_head)
            status_card.append(progress)
            status_card.append(status_scroll)
            status_card.append(approval_box)
            root_box.append(status_card)

            # Tier 2: Human-Yield strip + compact activity log
            yield_lbl = Gtk.Label(label=controller.human_yield_status_text())
            yield_lbl.add_css_class("solace-yield-strip")
            yield_lbl.add_css_class("numeric")
            yield_lbl.set_xalign(0.0)
            root_box.append(yield_lbl)

            log_scroll = Gtk.ScrolledWindow()
            log_scroll.set_vexpand(True)
            log_scroll.set_min_content_height(100)
            log_list = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            log_scroll.set_child(log_list)
            root_box.append(log_scroll)

            # Tier 3: Collapsed Advanced Settings Expander
            adv_exp = Gtk.Expander(label="고급 설정 ▾")
            adv_exp.add_css_class("solace-advanced")
            adv_exp.set_expanded(False)
            adv_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            adv_box.set_margin_top(6)

            url_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            url_entry = Gtk.Entry()
            url_entry.add_css_class("solace-entry")
            url_entry.set_hexpand(True)
            url_entry.set_text(controller.client.bridge_url)
            btn_apply_url = Gtk.Button(label="적용")
            btn_apply_url.add_css_class("solace-secondary")
            url_row.append(url_entry)
            url_row.append(btn_apply_url)
            adv_box.append(Gtk.Label(label="로컬 브리지 URL (루프백 전용)", xalign=0.0))
            adv_box.append(url_row)

            holdoff_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            holdoff_row.append(Gtk.Label(label="사람 입력 양보 쿨다운 (ms):", xalign=0.0))
            holdoff_spin = Gtk.SpinButton.new_with_range(500, 10000, 100)
            holdoff_spin.add_css_class("numeric")
            holdoff_spin.set_value(float(DEFAULT_YIELD_COOLDOWN_MS))
            holdoff_row.append(holdoff_spin)
            adv_box.append(holdoff_row)

            hmac_info = inspect_hmac_key_status(controller.hmac_key_file)
            adv_box.append(
                Gtk.Label(
                    label=f"승인 키 상태: {hmac_info['status_ko']} ({hmac_info['path']})",
                    xalign=0.0,
                )
            )
            hybrid_lbl = Gtk.Label(
                label=f"하이브리드 백엔드: {controller.last_status.backend_kind} (로컬 우선)",
                xalign=0.0,
            )
            adv_box.append(hybrid_lbl)
            voice_caps = controller.voice.probe_capabilities()
            adv_box.append(Gtk.Label(label=f"음성 파이프라인: {voice_caps.status_summary_ko()}", xalign=0.0))
            adv_exp.set_child(adv_box)
            root_box.append(adv_exp)

            def _sync_ui() -> None:
                for m, b in mode_buttons.items():
                    if m is controller.mode:
                        b.add_css_class("active")
                    else:
                        b.remove_css_class("active")
                for p, b in speed_buttons.items():
                    if p is controller.motion_profile:
                        b.add_css_class("active")
                    else:
                        b.remove_css_class("active")
                telemetry_lbl.set_text(controller.telemetry_pill_text())
                status_head.set_text(controller.status_headline_ko)
                status_detail.set_text(controller.status_detail_ko)
                progress.set_visible(controller.ui_state is UiState.LOADING)
                yield_lbl.set_text(controller.human_yield_status_text())

                for cls_name in ("state-warn", "state-err", "state-stale"):
                    status_card.remove_css_class(cls_name)
                if controller.safety_state in (SafetyState.AWAITING_APPROVAL, SafetyState.PREEMPTED):
                    status_card.add_css_class("state-warn")
                elif controller.safety_state is SafetyState.E_STOP or controller.ui_state is UiState.ERROR:
                    status_card.add_css_class("state-err")
                elif controller.safety_state is SafetyState.DISCONNECTED:
                    status_card.add_css_class("state-stale")

                ch = controller.pending_challenge
                approval_box.set_visible(ch is not None)
                if ch is not None:
                    approval_digest_lbl.set_text(f"SHA256 {ch.short_digest()}")

                child = log_list.get_first_child()
                while child is not None:
                    nxt = child.get_next_sibling()
                    log_list.remove(child)
                    child = nxt
                for entry in reversed(controller.logs):
                    row = Gtk.Label(label=f"[{entry.timestamp}] {entry.message_ko}")
                    row.add_css_class("solace-log-row")
                    row.add_css_class("numeric")
                    row.set_xalign(0.0)
                    row.set_ellipsize(Pango.EllipsizeMode.END)
                    log_list.append(row)

            for m, btn in mode_buttons.items():
                btn.connect("clicked", lambda _b, _m=m: (controller.set_mode(_m), _sync_ui()))
            for p, btn in speed_buttons.items():
                btn.connect("clicked", lambda _b, _p=p: (controller.set_motion_profile(_p), _sync_ui()))

            btn_estop.connect("clicked", lambda _b: (controller.trigger_estop("user_button"), _sync_ui()))
            btn_rollback.connect("clicked", lambda _b: (controller.trigger_rollback(), _sync_ui()))
            btn_marks.connect("clicked", lambda _b: (controller.toggle_marks(), _sync_ui()))
            btn_voice.connect(
                "clicked",
                lambda _b: (
                    controller.append_log(controller.voice.probe_capabilities().status_summary_ko()),
                    _sync_ui(),
                ),
            )
            btn_run.connect("clicked", lambda _b: (controller.submit_goal(cmd_entry.get_text()), _sync_ui()))
            cmd_entry.connect("activate", lambda _e: (controller.submit_goal(cmd_entry.get_text()), _sync_ui()))
            # Human-click-only approval callback
            btn_approve.connect(
                "clicked",
                lambda _b: (controller.approve_pending_on_human_click(is_physical_human_click=True), _sync_ui()),
            )
            btn_reject.connect("clicked", lambda _b: (controller.reject_pending(), _sync_ui()))

            def _on_apply_url(_b: Any) -> None:
                try:
                    controller.client.set_bridge_url(url_entry.get_text())
                    controller.append_log(f"브리지 URL 변경: {controller.client.bridge_url}")
                    controller.refresh_status()
                    hybrid_lbl.set_text(f"하이브리드 백엔드: {controller.last_status.backend_kind} (로컬 우선)")
                except ValueError as exc:
                    controller.append_log(f"루프백 URL 오류: {exc}")
                _sync_ui()

            btn_apply_url.connect("clicked", _on_apply_url)
            holdoff_spin.connect(
                "value-changed",
                lambda sp: (controller.set_holdoff_cooldown_ms(int(sp.get_value())), _sync_ui()),
            )

            controller.overlay.start()
            controller.refresh_status()
            _sync_ui()

            GLib.timeout_add(1500, lambda: (controller.refresh_status(), _sync_ui(), True)[2])
            win.connect("close-request", lambda _w: (controller.close(), False)[1])
            win.present()

    app = SolaceGtk4App()
    try:
        return int(app.run([]))
    finally:
        controller.close()
