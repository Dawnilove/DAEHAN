# SPDX-License-Identifier: Apache-2.0
"""Forbidden actuation key scanner, outbound response shield, and client wire validator."""
from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet
import hmac
import json
from typing import Any

from saebyeok_edge.contract import (
    ALLOWED_OBJECT_KEYS,
    ALLOWED_RESPONSE_KEYS,
    CAPTURE_STAMP_ECHO_TOLERANCE_S,
    FORBIDDEN_COMMAND_KEYS,
    MAX_COORD_ABS_M,
    MAX_FOOTPRINT_POINTS,
    MAX_IMAGE_DIM_PX,
    MAX_JSON_DEPTH,
    MAX_OBJECTS,
    MAX_RESPONSE_BYTES,
    MAX_SERVER_INFER_MS,
    MIN_FOOTPRINT_POINTS,
    SHA256_HEX_RE,
    EdgeContractError,
    EdgeInferResponse,
    EdgeObject,
    ForbiddenCommandError,
    ResponseShieldError,
    is_clean_ascii_str,
    is_finite_number,
    is_int,
    reject_non_finite_json_constant,
)


def scan_forbidden_keys(node: Any, *, max_depth: int = MAX_JSON_DEPTH) -> str | None:
    """Recursively scan nested mappings/sequences for the 15 forbidden command keys."""

    def _walk(current: Any, depth: int) -> str | None:
        if depth > max_depth:
            raise EdgeContractError("JSON nesting depth exceeded ceiling", code="json_depth_exceeded")
        if isinstance(current, Mapping):
            for key, val in current.items():
                if not isinstance(key, str):
                    raise EdgeContractError("non-string mapping key", code="invalid_key_type")
                if key in FORBIDDEN_COMMAND_KEYS:
                    return key
                found = _walk(val, depth + 1)
                if found is not None:
                    return found
        elif isinstance(current, (list, tuple)):
            for item in current:
                found = _walk(item, depth + 1)
                if found is not None:
                    return found
        return None

    return _walk(node, 0)


def validate_object_mapping(
    raw_obj: EdgeObject | Mapping[str, Any],
    *,
    err_cls: type[EdgeContractError],
) -> EdgeObject:
    data = raw_obj.to_dict() if isinstance(raw_obj, EdgeObject) else raw_obj
    if not isinstance(data, Mapping):
        raise err_cls("object entry must be a mapping", code="invalid_object")

    forbidden = scan_forbidden_keys(data)
    if forbidden is not None:
        raise err_cls(f"E_FORBIDDEN_ACTUATION_KEY:{forbidden}", code="forbidden_command_field")

    extra_keys = set(data.keys()) - ALLOWED_OBJECT_KEYS
    if extra_keys:
        raise err_cls(f"unexpected object fields: {sorted(extra_keys)!r}", code="invalid_object_schema")

    class_id = data.get("class_id")
    if not is_clean_ascii_str(class_id):
        raise err_cls("invalid object class_id", code="invalid_string")
    assert isinstance(class_id, str)

    raw_conf = data.get("confidence")
    if not is_finite_number(raw_conf):
        raise err_cls("non-finite object confidence", code="non_finite_value")
    confidence = float(raw_conf)  # type: ignore[arg-type]
    if not (0.0 <= confidence <= 1.0):
        raise err_cls("confidence outside [0.0, 1.0]", code="confidence_out_of_range")

    raw_fp = data.get("footprint")
    if not isinstance(raw_fp, (list, tuple)) or not (MIN_FOOTPRINT_POINTS <= len(raw_fp) <= MAX_FOOTPRINT_POINTS):
        raise err_cls("footprint must contain 3..16 [x, y] vertices", code="invalid_footprint")
    fp_pts: list[tuple[float, float]] = []
    for pt in raw_fp:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise err_cls("footprint vertex must be a 2-element [x, y] pair", code="invalid_footprint")
        if not (is_finite_number(pt[0]) and is_finite_number(pt[1])):
            raise err_cls("non-finite footprint coordinate", code="non_finite_value")
        x, y = float(pt[0]), float(pt[1])
        if abs(x) > MAX_COORD_ABS_M or abs(y) > MAX_COORD_ABS_M:
            raise err_cls("footprint coordinate outside [-10.0, 10.0] m", code="coord_out_of_range")
        fp_pts.append((x, y))

    track_id = data.get("track_id")
    if not is_int(track_id) or int(track_id) < 0:  # type: ignore[arg-type]
        raise err_cls("track_id must be a non-negative integer", code="invalid_track_id")

    vx_raw, vy_raw = data.get("vx"), data.get("vy")
    if not (is_finite_number(vx_raw) and is_finite_number(vy_raw)):
        raise err_cls("vx and vy must be finite numbers", code="non_finite_value")

    raw_cov = data.get("cov_xy")
    if not isinstance(raw_cov, (list, tuple)) or len(raw_cov) != 4 or not all(is_finite_number(v) for v in raw_cov):
        raise err_cls("cov_xy must contain 4 finite numbers", code="invalid_covariance")
    cov_xy = (float(raw_cov[0]), float(raw_cov[1]), float(raw_cov[2]), float(raw_cov[3]))

    raw_bbox = data.get("bbox_px")
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4 or not all(is_int(v) for v in raw_bbox):
        raise err_cls("bbox_px must contain 4 integers [x, y, w, h]", code="invalid_bbox")
    bx, by, bw, bh = int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3])
    if bw <= 0 or bh <= 0 or abs(bx) > MAX_IMAGE_DIM_PX or abs(by) > MAX_IMAGE_DIM_PX:
        raise err_cls("bbox_px dimensions out of valid pixel range", code="invalid_bbox")
    if bw > MAX_IMAGE_DIM_PX or bh > MAX_IMAGE_DIM_PX:
        raise err_cls("bbox_px width/height exceeds maximum image dimension", code="invalid_bbox")

    return EdgeObject(
        class_id=class_id,
        confidence=confidence,
        footprint=tuple(fp_pts),
        track_id=int(track_id),  # type: ignore[arg-type]
        vx=float(vx_raw),  # type: ignore[arg-type]
        vy=float(vy_raw),  # type: ignore[arg-type]
        cov_xy=cov_xy,
        bbox_px=(bx, by, bw, bh),
    )


def serialize_infer_response(
    response: EdgeInferResponse | Mapping[str, Any],
    *,
    expected_session_id: str,
    pinned_model_sha256: str,
    last_seq: int = 0,
    max_server_infer_ms: float = MAX_SERVER_INFER_MS,
) -> bytes:
    """Outbound wire shield: validate all invariants, forbid NaN/actuation keys, cap <= 1 MiB."""
    raw_map = response.to_dict() if isinstance(response, EdgeInferResponse) else response
    if not isinstance(raw_map, Mapping):
        raise ResponseShieldError("response root must be a mapping")

    forbidden = scan_forbidden_keys(raw_map)
    if forbidden is not None:
        raise ResponseShieldError(
            f"E_FORBIDDEN_ACTUATION_KEY:{forbidden}",
            code="forbidden_command_field",
        )

    extra_top = set(raw_map.keys()) - ALLOWED_RESPONSE_KEYS
    if extra_top:
        raise ResponseShieldError(f"unexpected response keys: {sorted(extra_top)!r}")

    source_id = raw_map.get("source_id")
    session_id = raw_map.get("session_id")
    model_id = raw_map.get("model_id")
    model_sha256 = raw_map.get("model_sha256")
    if not (is_clean_ascii_str(source_id) and is_clean_ascii_str(session_id) and is_clean_ascii_str(model_id)):
        raise ResponseShieldError("source_id, session_id, and model_id must be clean ASCII strings")
    assert isinstance(source_id, str) and isinstance(session_id, str) and isinstance(model_id, str)
    if session_id != expected_session_id:
        raise ResponseShieldError("outbound session_id mismatch")
    if not isinstance(model_sha256, str) or not SHA256_HEX_RE.fullmatch(model_sha256):
        raise ResponseShieldError("outbound model_sha256 is not 64 lowercase hex")
    if not hmac.compare_digest(model_sha256, pinned_model_sha256):
        raise ResponseShieldError("outbound model_sha256 does not match pinned ONNX hash")

    seq = raw_map.get("seq")
    if not is_int(seq) or int(seq) <= last_seq:  # type: ignore[arg-type]
        raise ResponseShieldError(f"outbound seq {seq!r} must be > last_seq ({last_seq})")

    capture_stamp_s = raw_map.get("capture_stamp_s")
    if not is_finite_number(capture_stamp_s) or float(capture_stamp_s) <= 0.0:  # type: ignore[arg-type]
        raise ResponseShieldError("outbound capture_stamp_s must be finite and > 0")

    server_infer_ms = raw_map.get("server_infer_ms")
    if not is_finite_number(server_infer_ms):
        raise ResponseShieldError("outbound server_infer_ms must be finite")
    infer_ms_f = float(server_infer_ms)  # type: ignore[arg-type]
    if not (0.0 <= infer_ms_f <= float(max_server_infer_ms)):
        raise ResponseShieldError(
            f"outbound server_infer_ms {infer_ms_f:.3f} outside [0.0, {max_server_infer_ms:.1f}] SLA",
            code="deadline_exceeded",
        )

    raw_objects = raw_map.get("objects")
    if not isinstance(raw_objects, (list, tuple)) or len(raw_objects) > MAX_OBJECTS:
        raise ResponseShieldError(f"outbound objects must be a list of <= {MAX_OBJECTS} items")

    clean_objects = tuple(validate_object_mapping(item, err_cls=ResponseShieldError) for item in raw_objects)
    canonical = EdgeInferResponse(
        source_id=source_id,
        session_id=session_id,
        seq=int(seq),  # type: ignore[arg-type]
        capture_stamp_s=float(capture_stamp_s),  # type: ignore[arg-type]
        model_id=model_id,
        model_sha256=model_sha256,
        server_infer_ms=infer_ms_f,
        objects=clean_objects,
    )

    try:
        encoded = json.dumps(canonical.to_dict(), separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ResponseShieldError(f"JSON serialization failed (allow_nan=False): {exc}") from exc

    if len(encoded) > MAX_RESPONSE_BYTES:
        raise ResponseShieldError(
            f"serialized response {len(encoded)} B exceeds 1 MiB ceiling",
            code="response_too_large",
        )
    return encoded


def validate_edge_wire_response(
    raw_bytes: bytes,
    *,
    expected_session_id: str,
    allowed_model_sha256: AbstractSet[str],
    last_seq: int = 0,
    expected_capture_stamp_s: float | None = None,
) -> EdgeInferResponse:
    """Client-side symmetrical wire validator matching Robot L3 edge_protocol invariants."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise EdgeContractError("empty response payload", code="empty_payload")
    if len(raw_bytes) > MAX_RESPONSE_BYTES:
        raise EdgeContractError("response exceeds 1 MiB cap", code="payload_too_large")

    try:
        payload = json.loads(bytes(raw_bytes).decode("utf-8"), parse_constant=reject_non_finite_json_constant)
    except EdgeContractError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise EdgeContractError("malformed response JSON", code="malformed_json") from exc

    if not isinstance(payload, dict):
        raise EdgeContractError("response root must be an object", code="invalid_schema")

    forbidden = scan_forbidden_keys(payload)
    if forbidden is not None:
        raise ForbiddenCommandError(forbidden)

    unknown_top = set(payload.keys()) - ALLOWED_RESPONSE_KEYS
    if unknown_top:
        raise EdgeContractError(
            f"unexpected response keys rejected: {sorted(unknown_top)!r}",
            code="unknown_field",
        )

    source_id = payload.get("source_id")
    session_id = payload.get("session_id")
    model_id = payload.get("model_id")
    model_sha256 = payload.get("model_sha256")
    if not (is_clean_ascii_str(source_id) and is_clean_ascii_str(session_id) and is_clean_ascii_str(model_id)):
        raise EdgeContractError("invalid identifier strings in response", code="invalid_string")
    assert isinstance(source_id, str) and isinstance(session_id, str) and isinstance(model_id, str)
    if session_id != expected_session_id:
        raise EdgeContractError("response session_id mismatch", code="session_mismatch")
    if not isinstance(model_sha256, str) or not SHA256_HEX_RE.fullmatch(model_sha256):
        raise EdgeContractError("invalid model_sha256 format", code="model_not_allowed")
    if not allowed_model_sha256 or model_sha256 not in allowed_model_sha256:
        raise EdgeContractError("model_sha256 not in allowlist", code="model_not_allowed")

    seq = payload.get("seq")
    if not is_int(seq) or int(seq) <= last_seq:  # type: ignore[arg-type]
        raise EdgeContractError("non-monotonic response seq", code="seq_regress")

    capture_stamp_s = payload.get("capture_stamp_s")
    if not is_finite_number(capture_stamp_s) or float(capture_stamp_s) <= 0.0:  # type: ignore[arg-type]
        raise EdgeContractError("invalid capture_stamp_s", code="invalid_stamp")
    if expected_capture_stamp_s is not None:
        if abs(float(capture_stamp_s) - float(expected_capture_stamp_s)) > CAPTURE_STAMP_ECHO_TOLERANCE_S:  # type: ignore[arg-type]
            raise EdgeContractError("capture_stamp_s echo mismatch", code="capture_stamp_mismatch")

    server_infer_ms = payload.get("server_infer_ms")
    if not is_finite_number(server_infer_ms) or not (0.0 <= float(server_infer_ms) <= MAX_SERVER_INFER_MS):  # type: ignore[arg-type]
        raise EdgeContractError("server_infer_ms out of [0.0, 80.0] range", code="invalid_infer_ms")

    raw_objects = payload.get("objects")
    if not isinstance(raw_objects, list) or len(raw_objects) > MAX_OBJECTS:
        raise EdgeContractError("invalid objects array", code="invalid_objects")

    parsed_objects = tuple(validate_object_mapping(obj, err_cls=EdgeContractError) for obj in raw_objects)
    return EdgeInferResponse(
        source_id=source_id,
        session_id=session_id,
        seq=int(seq),  # type: ignore[arg-type]
        capture_stamp_s=float(capture_stamp_s),  # type: ignore[arg-type]
        model_id=model_id,
        model_sha256=model_sha256,
        server_infer_ms=float(server_infer_ms),  # type: ignore[arg-type]
        objects=parsed_objects,
    )
