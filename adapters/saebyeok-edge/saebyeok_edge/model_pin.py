# SPDX-License-Identifier: Apache-2.0
"""Single-read O_NOFOLLOW ONNX / TensorRT SHA-256 pin verification and manifest loader."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import stat

from saebyeok_edge.contract import (
    DEFAULT_MODEL_ID,
    SHA256_HEX_RE,
    ModelPinError,
    VerifiedModelPin,
    is_clean_ascii_str,
    reject_non_finite_json_constant,
)


def _open_regular_nofollow(file_path: Path, *, label: str) -> int:
    if not isinstance(file_path, Path):
        file_path = Path(file_path)
    try:
        if file_path.is_symlink():
            raise ModelPinError(f"{label} path must not be a symlink: {file_path}")
    except OSError as exc:
        raise ModelPinError(f"cannot stat {label} path {file_path}: {exc}") from exc

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(file_path), flags)
    except OSError as exc:
        raise ModelPinError(f"failed to open {label} file {file_path}: {exc}") from exc

    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise ModelPinError(f"failed to fstat {label} file {file_path}: {exc}") from exc

    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise ModelPinError(f"{label} target is not a regular file: {file_path}")
    if st.st_size <= 0:
        os.close(fd)
        raise ModelPinError(f"{label} file is empty: {file_path}")
    return fd


def _hash_regular_file_nofollow(file_path: Path, *, label: str) -> str:
    """Compute SHA-256 of a non-empty regular file while rejecting symlinks (O_NOFOLLOW)."""
    fd = _open_regular_nofollow(Path(file_path), label=label)
    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total_bytes += len(chunk)
            hasher.update(chunk)
    finally:
        os.close(fd)

    if total_bytes <= 0:
        raise ModelPinError(f"{label} file read produced 0 bytes: {file_path}")
    return hasher.hexdigest()


def read_pinned_bytes(
    file_path: Path | str,
    expected_sha256: str,
    *,
    label: str = "ONNX model",
) -> bytes:
    """Read file bytes in a single O_NOFOLLOW descriptor pass and verify SHA-256 (zero TOCTOU)."""
    if not isinstance(expected_sha256, str) or not SHA256_HEX_RE.fullmatch(expected_sha256):
        raise ModelPinError("expected_sha256 must be 64 lowercase hexadecimal characters")

    resolved = Path(file_path)
    fd = _open_regular_nofollow(resolved, label=label)
    chunks: list[bytes] = []
    hasher = hashlib.sha256()
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
            hasher.update(chunk)
    finally:
        os.close(fd)

    raw = b"".join(chunks)
    if not raw:
        raise ModelPinError(f"{label} file read produced 0 bytes: {resolved}")
    actual_sha = hasher.hexdigest()
    if not hmac.compare_digest(actual_sha, expected_sha256):
        raise ModelPinError(
            f"{label} SHA-256 pin mismatch for {resolved.name}: "
            f"expected {expected_sha256}, got {actual_sha}"
        )
    return raw


def verify_onnx_sha256_pin(
    onnx_path: Path | str,
    expected_sha256: str,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    engine_path: Path | str | None = None,
    expected_engine_sha256: str | None = None,
) -> VerifiedModelPin:
    """Verify ONNX file SHA-256 against the pinned 64-hex digest (Fail-Closed)."""
    if not is_clean_ascii_str(model_id):
        raise ModelPinError("model_id must be a non-empty clean ASCII string (<=64 chars)")
    if not isinstance(expected_sha256, str) or not SHA256_HEX_RE.fullmatch(expected_sha256):
        raise ModelPinError("expected_sha256 must be 64 lowercase hexadecimal characters")

    resolved_onnx = Path(onnx_path)
    actual_onnx_sha = _hash_regular_file_nofollow(resolved_onnx, label="ONNX model")
    if not hmac.compare_digest(actual_onnx_sha, expected_sha256):
        raise ModelPinError(
            f"ONNX SHA-256 pin mismatch for {resolved_onnx.name}: "
            f"expected {expected_sha256}, got {actual_onnx_sha}"
        )

    resolved_engine: Path | None = None
    verified_engine_sha: str | None = None
    if engine_path is not None or expected_engine_sha256 is not None:
        if engine_path is None or expected_engine_sha256 is None:
            raise ModelPinError("engine_path and expected_engine_sha256 must be provided together")
        if not isinstance(expected_engine_sha256, str) or not SHA256_HEX_RE.fullmatch(expected_engine_sha256):
            raise ModelPinError("expected_engine_sha256 must be 64 lowercase hexadecimal characters")
        resolved_engine = Path(engine_path)
        actual_engine_sha = _hash_regular_file_nofollow(resolved_engine, label="TensorRT engine")
        if not hmac.compare_digest(actual_engine_sha, expected_engine_sha256):
            raise ModelPinError(
                f"TensorRT engine SHA-256 pin mismatch for {resolved_engine.name}: "
                f"expected {expected_engine_sha256}, got {actual_engine_sha}"
            )
        verified_engine_sha = actual_engine_sha

    return VerifiedModelPin(
        model_id=model_id,
        onnx_path=resolved_onnx,
        onnx_sha256=actual_onnx_sha,
        engine_path=resolved_engine,
        engine_sha256=verified_engine_sha,
    )


def _resolve_manifest_child(base_dir: Path, raw_rel: str, *, field_name: str) -> Path:
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ModelPinError(f"manifest {field_name} must be a non-empty string")
    candidate = Path(raw_rel)
    if ".." in candidate.parts:
        raise ModelPinError(f"path traversal '..' forbidden in manifest {field_name}")
    if candidate.is_absolute():
        return candidate
    return base_dir / candidate


def load_and_verify_manifest(manifest_path: Path | str) -> VerifiedModelPin:
    """Load model manifest JSON and fail closed if ONNX SHA-256 does not match disk."""
    mpath = Path(manifest_path)
    fd = _open_regular_nofollow(mpath, label="model manifest")
    chunks: list[bytes] = []
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)

    try:
        raw_text = b"".join(chunks).decode("utf-8")
        data = json.loads(raw_text, parse_constant=reject_non_finite_json_constant)
    except Exception as exc:
        raise ModelPinError(f"invalid model manifest JSON at {mpath}: {exc}") from exc

    if not isinstance(data, dict):
        raise ModelPinError("model manifest root must be a JSON object")

    model_id = data.get("model_id", DEFAULT_MODEL_ID)
    onnx_raw = data.get("onnx_path")
    onnx_sha = data.get("onnx_sha256")
    if not isinstance(onnx_raw, str) or not isinstance(onnx_sha, str):
        raise ModelPinError("manifest requires string fields 'onnx_path' and 'onnx_sha256'")

    base_dir = mpath.parent
    onnx_target = _resolve_manifest_child(base_dir, onnx_raw, field_name="onnx_path")

    engine_raw = data.get("engine_path")
    engine_sha = data.get("engine_sha256")
    engine_target: Path | None = None
    if engine_raw is not None:
        engine_target = _resolve_manifest_child(base_dir, engine_raw, field_name="engine_path")

    return verify_onnx_sha256_pin(
        onnx_target,
        onnx_sha,
        model_id=model_id,
        engine_path=engine_target,
        expected_engine_sha256=engine_sha,
    )
