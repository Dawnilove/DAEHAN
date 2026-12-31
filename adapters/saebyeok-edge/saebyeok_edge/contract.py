# SPDX-License-Identifier: Apache-2.0
"""Pure L3 /v1/infer wire contract constants, types, exceptions, and port protocol.

Leaf layer: imports zero sibling `saebyeok_edge` modules and zero external packages.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Protocol

DEFAULT_SOURCE_ID = "saebyeok-l3-4070s"
DEFAULT_MODEL_ID = "rfdetr_nano_trt_fp16"

MAX_REQUEST_BYTES = 2 * 1024 * 1024  # 2 MiB hard request cap
MAX_RESPONSE_BYTES = 1 * 1024 * 1024  # 1 MiB hard response cap
MAX_DECOMPRESSED_IMAGE_BYTES = 16 * 1024 * 1024  # 16 MiB zlib bomb shield
MAX_SERVER_INFER_MS = 80.0
DEFAULT_STAMP_TTL_S = 0.300
CAPTURE_STAMP_ECHO_TOLERANCE_S = 0.001

MAX_OBJECTS = 32
MIN_FOOTPRINT_POINTS = 3
MAX_FOOTPRINT_POINTS = 16
MAX_COORD_ABS_M = 10.0
MAX_IMAGE_DIM_PX = 8192
MAX_STRING_LEN = 64
MAX_JSON_DEPTH = 32

ENCODING_JPEG = "jpeg"
ENCODING_RGB_ZLIB = "rgb8+zlib"
ENCODING_MONO_ZLIB = "mono8+zlib"
ALLOWED_ENCODINGS: frozenset[str] = frozenset(
    {
        ENCODING_JPEG,
        ENCODING_RGB_ZLIB,
        ENCODING_MONO_ZLIB,
    }
)

# Strictly forbidden 15 actuation / override command keys (Fail-Closed).
FORBIDDEN_COMMAND_KEYS: frozenset[str] = frozenset(
    {
        "cmd",
        "command",
        "commands",
        "twist",
        "linear_x",
        "angular_z",
        "clear_stop",
        "reset_estop",
        "estop_reset",
        "speed_override",
        "clear_obstacles",
        "unlock",
        "goal",
        "goal_pose",
        "override",
    }
)

ALLOWED_REQUEST_KEYS: frozenset[str] = frozenset(
    {
        "session_id",
        "frame_seq",
        "seq",
        "capture_stamp_s",
        "encoding",
        "width",
        "height",
        "source_width",
        "source_height",
        "rgb_b64",
        "depth_matched",
        "depth_stamp_s",
        "depth_16uc1_zlib_b64",
        "camera_fl_px",
        "base_from_cam_se3",
        "rtt_ms",
        "pi_temp_c",
    }
)

ALLOWED_RESPONSE_KEYS: frozenset[str] = frozenset(
    {
        "source_id",
        "session_id",
        "seq",
        "capture_stamp_s",
        "model_id",
        "model_sha256",
        "server_infer_ms",
        "objects",
    }
)

ALLOWED_OBJECT_KEYS: frozenset[str] = frozenset(
    {
        "class_id",
        "confidence",
        "footprint",
        "track_id",
        "vx",
        "vy",
        "cov_xy",
        "bbox_px",
    }
)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class EdgeContractError(ValueError):
    """Raised when an incoming L3 request or wire payload violates the contract."""

    def __init__(self, message: str, *, code: str = "contract_violation", http_status: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status


class PayloadTooLargeError(EdgeContractError):
    """Raised when a raw body exceeds 2 MiB or a compressed buffer exceeds 16 MiB."""

    def __init__(self, message: str, *, code: str = "payload_too_large") -> None:
        super().__init__(message, code=code, http_status=413)


class ForbiddenCommandError(EdgeContractError):
    """Raised when any of the 15 forbidden actuation keys appears in a payload."""

    def __init__(self, key_name: str) -> None:
        super().__init__(
            f"forbidden actuation command key rejected: {key_name!r}",
            code="forbidden_command_field",
            http_status=422,
        )
        self.key_name = key_name


class ResponseShieldError(EdgeContractError):
    """Raised when outbound server serialization violates L3 safety invariants."""

    def __init__(self, message: str, *, code: str = "response_shield_blocked") -> None:
        super().__init__(message, code=code, http_status=500)


class ModelPinError(RuntimeError):
    """Raised at startup when the ONNX manifest or SHA-256 pin verification fails."""


class BackendUnavailableError(RuntimeError):
    """Raised when an optional ONNX Runtime or TensorRT backend package is unavailable."""


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def is_clean_ascii_str(value: Any, *, max_len: int = MAX_STRING_LEN, allow_empty: bool = False) -> bool:
    if not isinstance(value, str):
        return False
    if not allow_empty and not value:
        return False
    if len(value) > max_len:
        return False
    return all(32 <= ord(ch) < 127 for ch in value)


def reject_non_finite_json_constant(token: str) -> Any:
    raise EdgeContractError(f"non-finite JSON constant rejected: {token}", code="non_finite_value")


@dataclass(frozen=True)
class VerifiedModelPin:
    """Immutable proof record for a startup-verified ONNX model and optional TRT engine."""

    model_id: str
    onnx_path: Path
    onnx_sha256: str
    engine_path: Path | None = None
    engine_sha256: str | None = None


@dataclass(frozen=True)
class EdgeInferRequest:
    """Validated canonical L3 /v1/infer request."""

    session_id: str
    frame_seq: int
    capture_stamp_s: float
    encoding: str
    width: int
    height: int
    source_width: int
    source_height: int
    rgb_bytes: bytes
    depth_matched: bool
    depth_stamp_s: float | None = None
    depth_bytes: bytes | None = None
    camera_fl_px: tuple[float, float] | None = None
    base_from_cam_se3: tuple[float, ...] | None = None
    rtt_ms: float | None = None
    pi_temp_c: float | None = None


@dataclass(frozen=True)
class EdgeObject:
    """Canonical L3 detected obstacle object in robot base frame + source image bbox."""

    class_id: str
    confidence: float
    footprint: tuple[tuple[float, float], ...]
    track_id: int
    vx: float
    vy: float
    cov_xy: tuple[float, float, float, float]
    bbox_px: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "confidence": self.confidence,
            "footprint": [[pt[0], pt[1]] for pt in self.footprint],
            "track_id": self.track_id,
            "vx": self.vx,
            "vy": self.vy,
            "cov_xy": list(self.cov_xy),
            "bbox_px": list(self.bbox_px),
        }


@dataclass(frozen=True)
class EdgeInferResponse:
    """Canonical L3 /v1/infer response matching the Robot L3 edge_protocol."""

    source_id: str
    session_id: str
    seq: int
    capture_stamp_s: float
    model_id: str
    model_sha256: str
    server_infer_ms: float
    objects: tuple[EdgeObject, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "session_id": self.session_id,
            "seq": self.seq,
            "capture_stamp_s": self.capture_stamp_s,
            "model_id": self.model_id,
            "model_sha256": self.model_sha256,
            "server_infer_ms": self.server_infer_ms,
            "objects": [obj.to_dict() for obj in self.objects],
        }


def scale_bbox_to_source(
    bbox_xywh: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    source_width: int,
    source_height: int,
) -> tuple[int, int, int, int]:
    """Scale decimated frame bounding box back to source camera pixel coordinates."""
    if width <= 0 or height <= 0 or source_width <= 0 or source_height <= 0:
        raise ValueError("image dimensions must be positive")
    sx = source_width / width
    sy = source_height / height
    x, y, w, h = bbox_xywh
    return (
        int(round(x * sx)),
        int(round(y * sy)),
        max(1, int(round(w * sx))),
        max(1, int(round(h * sy))),
    )


class InferenceBackend(Protocol):
    """Port interface for cleanroom L3 vision inference backends."""

    def infer(self, request: EdgeInferRequest) -> Sequence[EdgeObject | Mapping[str, Any]]:
        """Run single-frame detection and return canonical obstacle records."""
