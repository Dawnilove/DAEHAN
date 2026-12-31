# SPDX-License-Identifier: Apache-2.0
"""Isolated runtime path resolver and collision-free O_EXCL atomic JSON snapshot writer."""
from __future__ import annotations

from collections.abc import Mapping
import itertools
import json
import os
from pathlib import Path
import secrets
from typing import Any

DEFAULT_RUNTIME_SUBDIR = "saebyeok-ros2"
DEFAULT_SNAPSHOT_FILENAME = "ros2_state.json"

_TMP_SEQ = itertools.count(1)


def resolve_snapshot_path(
    snapshot_path: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve isolated `saebyeok-ros2/ros2_state.json` path safely without traversal."""
    if snapshot_path is not None:
        candidate = Path(snapshot_path)
        if ".." in candidate.parts:
            raise PermissionError("Path traversal '..' forbidden in snapshot_path")
        return candidate

    source = os.environ if env is None else env
    xdg_raw = source.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_raw:
        xdg_path = Path(xdg_raw)
        if not xdg_path.is_absolute() or ".." in xdg_path.parts:
            raise PermissionError(
                f"XDG_RUNTIME_DIR must be a clean absolute path, got {xdg_raw!r}"
            )
        return xdg_path / DEFAULT_RUNTIME_SUBDIR / DEFAULT_SNAPSHOT_FILENAME

    run_isolated = Path("/run") / DEFAULT_RUNTIME_SUBDIR
    if run_isolated.is_dir() and os.access(run_isolated, os.W_OK):
        return run_isolated / DEFAULT_SNAPSHOT_FILENAME

    user_run_base = Path(f"/run/user/{os.getuid()}")
    if user_run_base.is_dir() and os.access(user_run_base, os.W_OK):
        return user_run_base / DEFAULT_RUNTIME_SUBDIR / DEFAULT_SNAPSHOT_FILENAME

    return run_isolated / DEFAULT_SNAPSHOT_FILENAME


class AtomicSnapshotWriter:
    """Writes JSON snapshots via unique O_EXCL temp files and atomic `os.replace()`."""

    def __init__(
        self,
        target_path: Path,
        *,
        fsync_on_write: bool = False,
    ) -> None:
        if ".." in target_path.parts:
            raise PermissionError("Path traversal '..' forbidden in target_path")
        self._target_path = target_path
        self._fsync_on_write = bool(fsync_on_write)
        self._write_count = 0
        self._write_errors = 0

    @property
    def target_path(self) -> Path:
        return self._target_path

    @property
    def write_count(self) -> int:
        return self._write_count

    @property
    def write_errors(self) -> int:
        return self._write_errors

    def record_write_error(self) -> None:
        self._write_errors += 1

    def write(self, payload_dict: Mapping[str, Any]) -> Path:
        """Atomically serialize and commit `payload_dict` without tmpfs fsync overhead."""
        target_path = self._target_path
        parent_dir = target_path.parent
        parent_dir.mkdir(parents=True, exist_ok=True, mode=0o750)
        if parent_dir.is_symlink():
            raise PermissionError(f"Symlink snapshot directory rejected: {parent_dir}")
        if target_path.is_symlink():
            raise PermissionError(f"Symlink snapshot target rejected: {target_path}")

        encoded = (
            json.dumps(
                payload_dict,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")

        seq = next(_TMP_SEQ)
        nonce = secrets.token_hex(4)
        tmp_path = parent_dir / f".{target_path.name}.{os.getpid()}.{seq}.{nonce}.tmp"

        nofollow = os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
        fd = os.open(tmp_path, flags, 0o640)
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            if self._fsync_on_write:
                os.fsync(fd)
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        else:
            os.close(fd)

        try:
            if target_path.is_symlink():
                raise PermissionError(f"Symlink snapshot target rejected: {target_path}")
            os.replace(tmp_path, target_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        self._write_count += 1
        return target_path
