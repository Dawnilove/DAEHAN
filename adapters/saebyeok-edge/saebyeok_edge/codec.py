# SPDX-License-Identifier: Apache-2.0
"""Bounded Base64/zlib codec and incoming L3 /v1/infer request parser."""
from __future__ import annotations

import base64
import hmac
import json
from typing import Any
import zlib

from saebyeok_edge.contract import (
    ALLOWED_ENCODINGS,
    ALLOWED_REQUEST_KEYS,
    DEFAULT_STAMP_TTL_S,
    ENCODING_MONO_ZLIB,
    ENCODING_RGB_ZLIB,
    MAX_DECOMPRESSED_IMAGE_BYTES,
    MAX_IMAGE_DIM_PX,
    MAX_REQUEST_BYTES,
    EdgeContractError,
    EdgeInferRequest,
    ForbiddenCommandError,
    PayloadTooLargeError,
    is_clean_ascii_str,
    is_finite_number,
    is_int,
    reject_non_finite_json_constant,
)
from saebyeok_edge.shield import scan_forbidden_keys


def decode_b64_strict(raw_b64: Any, *, field_name: str, max_decoded_bytes: int) -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64:
        raise EdgeContractError(f"{field_name} must be a non-empty base64 string", code="invalid_base64")
    if len(raw_b64) > max_decoded_bytes * 2:
        raise PayloadTooLargeError(f"{field_name} exceeds byte cap", code="payload_too_large")
    if not raw_b64.isascii():
        raise EdgeContractError(f"{field_name} contains non-ASCII characters", code="invalid_base64")
    try:
        decoded = base64.b64decode(raw_b64, validate=True)
    except ValueError as exc:
        raise EdgeContractError(f"malformed base64 in {field_name}", code="invalid_base64") from exc
    if not decoded:
        raise EdgeContractError(f"{field_name} decoded to empty bytes", code="empty_image")
    if len(decoded) > max_decoded_bytes:
        raise PayloadTooLargeError(f"{field_name} decoded size exceeds limit", code="payload_too_large")
    return decoded


def decompress_zlib_bounded(compressed: bytes, *, max_bytes: int = MAX_DECOMPRESSED_IMAGE_BYTES) -> bytes:
    decomp = zlib.decompressobj()
    try:
        head = decomp.decompress(compressed, max_bytes + 1)
        if len(head) > max_bytes or decomp.unconsumed_tail:
            raise PayloadTooLargeError(
                f"decompressed zlib stream exceeds {max_bytes} bytes",
                code="zlib_bomb_detected",
            )
        tail = decomp.flush(max_bytes + 1 - len(head))
    except zlib.error as exc:
        raise EdgeContractError(
            "corrupt zlib image payload",
            code="invalid_zlib_stream",
            http_status=400,
        ) from exc

    full = head + tail
    if len(full) > max_bytes:
        raise PayloadTooLargeError(
            f"decompressed zlib stream exceeds {max_bytes} bytes",
            code="zlib_bomb_detected",
        )
    if not decomp.eof:
        raise EdgeContractError(
            "truncated zlib image payload",
            code="truncated_zlib_stream",
            http_status=400,
        )
    return full


def parse_optional_camera_fl(raw: Any) -> tuple[float, float] | None:
    if raw is None:
        return None
    if is_finite_number(raw):
        fl = float(raw)
        if fl <= 0.0:
            raise EdgeContractError("camera_fl_px must be positive", code="invalid_camera_fl")
        return (fl, fl)
    if isinstance(raw, list) and len(raw) == 2 and all(is_finite_number(v) for v in raw):
        fx, fy = float(raw[0]), float(raw[1])
        if fx <= 0.0 or fy <= 0.0:
            raise EdgeContractError("camera_fl_px elements must be positive", code="invalid_camera_fl")
        return (fx, fy)
    raise EdgeContractError("invalid camera_fl_px format", code="invalid_camera_fl")


def parse_optional_se3(raw: Any) -> tuple[float, ...] | None:
    if raw is None:
        return None
    flat: list[float] = []
    if isinstance(raw, list) and len(raw) == 16 and all(is_finite_number(v) for v in raw):
        flat = [float(v) for v in raw]
    elif isinstance(raw, list) and len(raw) == 4 and all(isinstance(r, list) and len(r) == 4 for r in raw):
        for row in raw:
            if not all(is_finite_number(v) for v in row):
                raise EdgeContractError("non-finite base_from_cam_se3 element", code="invalid_se3")
            flat.extend(float(v) for v in row)
    else:
        raise EdgeContractError("base_from_cam_se3 must be 16 floats or 4x4 matrix", code="invalid_se3")
    return tuple(flat)


def parse_infer_request_bytes(
    raw_bytes: bytes,
    *,
    expected_session_id: str,
    now_s: float | None = None,
    enforce_stamp_ttl: bool = True,
    max_stamp_ttl_s: float = DEFAULT_STAMP_TTL_S,
    last_frame_seq: int | None = None,
) -> EdgeInferRequest:
    """Validate raw HTTP request body against the unified L3 /v1/infer contract."""
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise EdgeContractError("request body must be bytes", code="invalid_body_type")
    if len(raw_bytes) == 0:
        raise EdgeContractError("empty request body", code="empty_payload")
    if len(raw_bytes) > MAX_REQUEST_BYTES:
        raise PayloadTooLargeError(f"request body exceeds {MAX_REQUEST_BYTES} bytes")

    try:
        text = bytes(raw_bytes).decode("utf-8")
        payload = json.loads(text, parse_constant=reject_non_finite_json_constant)
    except EdgeContractError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise EdgeContractError("malformed UTF-8 or JSON payload", code="malformed_json") from exc

    if not isinstance(payload, dict):
        raise EdgeContractError("JSON payload root must be an object", code="invalid_schema")

    forbidden = scan_forbidden_keys(payload)
    if forbidden is not None:
        raise ForbiddenCommandError(forbidden)

    unknown_keys = set(payload.keys()) - ALLOWED_REQUEST_KEYS
    if unknown_keys:
        raise EdgeContractError(
            f"unexpected request fields rejected: {sorted(unknown_keys)!r}",
            code="unknown_field",
        )

    session_id = payload.get("session_id")
    if not is_clean_ascii_str(session_id):
        raise EdgeContractError("invalid session_id string", code="invalid_session_id")
    assert isinstance(session_id, str)
    if not hmac.compare_digest(session_id.encode("utf-8"), expected_session_id.encode("utf-8")):
        raise EdgeContractError("session_id does not match active session", code="session_mismatch")

    has_frame_seq = "frame_seq" in payload
    has_legacy_seq = "seq" in payload
    if not has_frame_seq and not has_legacy_seq:
        raise EdgeContractError("missing required frame_seq (or seq alias)", code="missing_frame_seq")
    if has_frame_seq and has_legacy_seq:
        fs_val, s_val = payload["frame_seq"], payload["seq"]
        if not (is_int(fs_val) and is_int(s_val)) or fs_val != s_val:
            raise EdgeContractError("conflicting frame_seq and seq values", code="ambiguous_frame_seq")
        frame_seq = int(fs_val)
    else:
        raw_seq = payload["frame_seq"] if has_frame_seq else payload["seq"]
        if not is_int(raw_seq):
            raise EdgeContractError("frame_seq must be an integer", code="invalid_frame_seq")
        frame_seq = int(raw_seq)

    if frame_seq < 0:
        raise EdgeContractError("frame_seq must be >= 0", code="negative_frame_seq")
    if last_frame_seq is not None and frame_seq <= last_frame_seq:
        raise EdgeContractError(
            f"non-monotonic frame_seq {frame_seq} <= {last_frame_seq}",
            code="seq_regress",
        )

    raw_stamp = payload.get("capture_stamp_s")
    if not is_finite_number(raw_stamp) or float(raw_stamp) <= 0.0:  # type: ignore[arg-type]
        raise EdgeContractError("capture_stamp_s must be a finite float > 0", code="invalid_capture_stamp")
    capture_stamp_s = float(raw_stamp)  # type: ignore[arg-type]

    if enforce_stamp_ttl:
        if now_s is None or not is_finite_number(now_s):
            raise EdgeContractError("valid reference clock required for TTL check", code="invalid_clock")
        if abs(float(now_s) - capture_stamp_s) > float(max_stamp_ttl_s):
            raise EdgeContractError(
                f"capture_stamp_s skew exceeds {max_stamp_ttl_s:.3f}s TTL",
                code="stamp_ttl_exceeded",
            )

    encoding = payload.get("encoding")
    if not isinstance(encoding, str) or encoding not in ALLOWED_ENCODINGS:
        raise EdgeContractError("encoding must be jpeg, rgb8+zlib, or mono8+zlib", code="invalid_encoding")

    dims: dict[str, int] = {}
    for dim_key in ("width", "height", "source_width", "source_height"):
        val = payload.get(dim_key)
        if not is_int(val) or not (0 < int(val) <= MAX_IMAGE_DIM_PX):  # type: ignore[arg-type]
            raise EdgeContractError(f"invalid dimension {dim_key}", code="invalid_dimensions")
        dims[dim_key] = int(val)  # type: ignore[arg-type]

    raw_rgb = decode_b64_strict(payload.get("rgb_b64"), field_name="rgb_b64", max_decoded_bytes=MAX_REQUEST_BYTES)
    if encoding in (ENCODING_RGB_ZLIB, ENCODING_MONO_ZLIB):
        pixels = decompress_zlib_bounded(raw_rgb, max_bytes=MAX_DECOMPRESSED_IMAGE_BYTES)
        channels = 3 if encoding == ENCODING_RGB_ZLIB else 1
        expected_len = dims["width"] * dims["height"] * channels
        if len(pixels) != expected_len:
            raise EdgeContractError(
                f"decompressed pixel length {len(pixels)} != {expected_len}",
                code="image_buffer_size_mismatch",
            )
        rgb_bytes = pixels
    else:
        rgb_bytes = raw_rgb

    depth_matched = payload.get("depth_matched")
    if not isinstance(depth_matched, bool):
        raise EdgeContractError("depth_matched must be a boolean", code="invalid_depth_matched")

    depth_stamp_s: float | None = None
    if payload.get("depth_stamp_s") is not None:
        raw_ds = payload["depth_stamp_s"]
        if not is_finite_number(raw_ds) or float(raw_ds) <= 0.0:
            raise EdgeContractError("depth_stamp_s must be a finite float > 0", code="invalid_depth_stamp")
        depth_stamp_s = float(raw_ds)

    depth_bytes: bytes | None = None
    if payload.get("depth_16uc1_zlib_b64") is not None:
        if not depth_matched:
            raise EdgeContractError(
                "depth_16uc1_zlib_b64 provided while depth_matched is False",
                code="inconsistent_depth_matched",
            )
        comp_depth = decode_b64_strict(
            payload["depth_16uc1_zlib_b64"],
            field_name="depth_16uc1_zlib_b64",
            max_decoded_bytes=MAX_REQUEST_BYTES,
        )
        depth_bytes = decompress_zlib_bounded(comp_depth, max_bytes=MAX_DECOMPRESSED_IMAGE_BYTES)
        expected_depth_len = dims["width"] * dims["height"] * 2
        if len(depth_bytes) != expected_depth_len:
            raise EdgeContractError(
                f"decompressed 16UC1 depth length {len(depth_bytes)} != {expected_depth_len}",
                code="depth_buffer_size_mismatch",
            )

    camera_fl = parse_optional_camera_fl(payload.get("camera_fl_px"))
    se3 = parse_optional_se3(payload.get("base_from_cam_se3"))

    rtt_ms: float | None = None
    if payload.get("rtt_ms") is not None:
        if not is_finite_number(payload["rtt_ms"]) or float(payload["rtt_ms"]) < 0.0:
            raise EdgeContractError("rtt_ms must be a non-negative finite number", code="invalid_rtt_ms")
        rtt_ms = float(payload["rtt_ms"])

    pi_temp_c: float | None = None
    if payload.get("pi_temp_c") is not None:
        if not is_finite_number(payload["pi_temp_c"]) or not (-50.0 <= float(payload["pi_temp_c"]) <= 150.0):
            raise EdgeContractError("pi_temp_c out of physical bounds", code="invalid_pi_temp_c")
        pi_temp_c = float(payload["pi_temp_c"])

    return EdgeInferRequest(
        session_id=session_id,
        frame_seq=frame_seq,
        capture_stamp_s=capture_stamp_s,
        encoding=encoding,
        width=dims["width"],
        height=dims["height"],
        source_width=dims["source_width"],
        source_height=dims["source_height"],
        rgb_bytes=rgb_bytes,
        depth_matched=depth_matched,
        depth_stamp_s=depth_stamp_s,
        depth_bytes=depth_bytes,
        camera_fl_px=camera_fl,
        base_from_cam_se3=se3,
        rtt_ms=rtt_ms,
        pi_temp_c=pi_temp_c,
    )
