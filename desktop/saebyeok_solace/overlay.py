# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Subprocess supervisor for the isolated GTK3/Cairo overlay worker (zero orphan PIDs)."""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any

from .models import ElementRef, MonitorRect, OverlayOp
from .overlay_worker import OverlaySceneState


class OverlayController:
    """Manages the isolated GTK3 overlay child process over stdin/stdout JSON-lines.

    Guarantees clean SIGTERM -> SIGKILL teardown via context manager, try/finally, and atexit.
    Supports `sim=True` (in-process OverlaySceneState) and `headless_subprocess=True` (real
    subprocess running `--headless` for cross-platform 0-orphan IPC verification).
    """

    def __init__(
        self,
        monitors: list[MonitorRect] | None = None,
        sim: bool = False,
        headless_subprocess: bool = False,
    ) -> None:
        self._monitors = monitors if monitors else MonitorRect.daehan_4070s_dual()
        self._sim = bool(sim)
        self._headless_subprocess = bool(headless_subprocess)
        self._local_scene: OverlaySceneState | None = OverlaySceneState(self._monitors) if self._sim else None
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._ready_info: dict[str, Any] | None = None
        self._seq: int = 0
        self._closed: bool = False
        atexit.register(self.close)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def ready_info(self) -> dict[str, Any] | None:
        return dict(self._ready_info) if self._ready_info is not None else None

    @property
    def local_scene(self) -> OverlaySceneState | None:
        return self._local_scene

    def __enter__(self) -> "OverlayController":
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()

    def start(self, timeout_sec: float = 4.0) -> dict[str, Any]:
        with self._lock:
            if self._sim:
                self._closed = False
                if self._local_scene is None:
                    self._local_scene = OverlaySceneState(self._monitors)
                self._ready_info = {
                    "event": "ready",
                    "pid": os.getpid(),
                    "gtk_version": "sim",
                    "click_through": True,
                    "monitors": len(self._monitors),
                }
                return dict(self._ready_info)

            if self._proc is not None and self._proc.poll() is None:
                return dict(self._ready_info or {"event": "ready", "pid": self._proc.pid})

            worker_mod = f"{__package__}.overlay_worker" if __package__ else "desktop.saebyeok_solace.overlay_worker"
            cmd = [sys.executable, "-m", worker_mod]
            if self._headless_subprocess:
                cmd.append("--headless")

            env = dict(os.environ)
            env.pop("GTK_THEME", None)  # DESIGN.md M-05: NEVER export GTK_THEME
            env["PYTHONUNBUFFERED"] = "1"

            # Direct argv execution (0 shell)
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
            self._closed = False

        ready = self._read_line_with_timeout(timeout_sec)
        if ready is None:
            self.close()
            raise RuntimeError("Overlay worker failed to emit ready handshake")
        self._ready_info = ready
        self.set_monitors(self._monitors)
        return dict(ready)

    def _read_line_with_timeout(self, timeout_sec: float) -> dict[str, Any] | None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return None
        result: list[dict[str, Any] | None] = [None]
        done = threading.Event()

        def _reader() -> None:
            try:
                line = proc.stdout.readline()  # type: ignore[union-attr]
                if line:
                    parsed = json.loads(line.strip())
                    if isinstance(parsed, dict):
                        result[0] = parsed
            except Exception:
                result[0] = None
            finally:
                done.set()

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        done.wait(timeout=max(0.1, timeout_sec))
        return result[0]

    def _send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            if self._sim:
                if self._local_scene is None:
                    self._local_scene = OverlaySceneState(self._monitors)
                return self._local_scene.process_command(payload)
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return None
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except OSError:
                return None
        return None

    def ping(self, timeout_sec: float = 2.0) -> dict[str, Any] | None:
        self._seq += 1
        cmd = {"op": "ping", "seq": self._seq}
        if self._sim:
            return self._send(cmd)
        self._send(cmd)
        return self._read_line_with_timeout(timeout_sec)

    def set_monitors(self, monitors: list[MonitorRect]) -> None:
        self._monitors = list(monitors)
        self._send({"op": "set_monitors", "monitors": [m.to_dict() for m in self._monitors]})

    def set_hud(self, mode_tag: str, visible: bool = True) -> None:
        self._send({"op": "set_hud", "mode": mode_tag, "visible": bool(visible)})

    def send_cursor_event(
        self,
        kind: str,
        coord: tuple[int, int] | None = None,
        bounds: tuple[int, int, int, int] | None = None,
        label: str | None = None,
        password: bool = False,
        actor_id: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "op": "cursor_event",
            "kind": kind,
            "password": bool(password),
        }
        if actor_id is not None:
            payload["actor_id"] = actor_id
        if coord is not None:
            payload["coord"] = [int(coord[0]), int(coord[1])]
        if bounds is not None:
            payload["bounds"] = [int(b) for b in bounds]
        if label is not None and not password and kind != "typing":
            payload["label"] = label
        self._send(payload)

    def show_marks(self, elements: list[ElementRef]) -> None:
        self._send(
            {
                "op": "show_marks",
                "marks": [
                    {
                        "mark_id": e.mark_id,
                        "bounds": list(e.bounds),
                        "label": e.label,
                        "is_password": e.is_password,
                    }
                    for e in elements[:64]
                ],
            }
        )

    def spotlight(
        self,
        bounds: tuple[int, int, int, int],
        caption: str,
        mark_id: int | None = None,
        step_ordinal: int = 1,
    ) -> None:
        self._send(
            {
                "op": "spotlight",
                "mark_id": mark_id,
                "bounds": [int(b) for b in bounds],
                "caption": caption,
                "step_ordinal": int(step_ordinal),
            }
        )

    def arrow(
        self,
        from_px: tuple[int, int],
        to_px: tuple[int, int],
        label: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "op": "arrow",
            "from_px": [int(from_px[0]), int(from_px[1])],
            "to_px": [int(to_px[0]), int(to_px[1])],
        }
        if label:
            payload["label"] = label
        self._send(payload)

    def clear_all(self) -> None:
        self._send({"op": "clear_all"})

    def apply_overlay_ops(self, ops: list[OverlayOp]) -> None:
        for op in ops:
            self._send(op.to_dict())

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._sim:
                if self._local_scene is not None:
                    self._local_scene.clear_all()
                return
            proc = self._proc
            self._proc = None

        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=0.5)
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
