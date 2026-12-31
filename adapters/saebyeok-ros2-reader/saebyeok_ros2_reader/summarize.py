# SPDX-License-Identifier: Apache-2.0
"""Telemetry payload sanitization and CompressedImage metadata summarization."""
from __future__ import annotations

import array
from collections import deque
from collections.abc import Mapping, Sequence
import hashlib
import math
from typing import Any

from .topics import TopicSpec

try:
    from rosidl_runtime_py.convert import (  # type: ignore[import-not-found]
        message_to_ordereddict as _ros_msg_to_dict,
    )
except ImportError:
    _ros_msg_to_dict = None


def _coerce_raw_image_bytes(raw_data: Any) -> bytes | None:
    if isinstance(raw_data, bytes):
        return raw_data
    if isinstance(raw_data, (bytearray, memoryview, array.array)):
        try:
            return bytes(raw_data)
        except (TypeError, ValueError):
            return None
    if isinstance(raw_data, Sequence) and not isinstance(raw_data, (str, bytes)):
        try:
            return bytes(raw_data)
        except (TypeError, ValueError):
            return None
    return None


def _extract_compressed_image_fields(msg: Any) -> tuple[str, bytes] | None:
    if isinstance(msg, Mapping):
        if "format" not in msg or "data" not in msg:
            return None
        fmt_val = msg["format"]
        data_val = msg["data"]
    else:
        if not (hasattr(msg, "format") and hasattr(msg, "data")):
            return None
        try:
            fmt_val = msg.format
            data_val = msg.data
        except AttributeError:
            return None

    if not isinstance(fmt_val, str):
        return None
    raw_bytes = _coerce_raw_image_bytes(data_val)
    if raw_bytes is None:
        return None
    return (fmt_val, raw_bytes)


def summarize_compressed_image(msg: Any) -> dict[str, Any]:
    """Summarize a ROS 2 CompressedImage into compact `{format, byte_len, sha256}` metadata."""
    extracted = _extract_compressed_image_fields(msg)
    if extracted is None:
        raise TypeError("message does not expose CompressedImage format and byte data")
    fmt_val, raw_bytes = extracted
    return {
        "format": fmt_val,
        "byte_len": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def sanitize_payload(
    value: Any,
    *,
    topic_spec: TopicSpec | None = None,
    _depth: int = 0,
) -> Any:
    """Convert telemetry payloads into strict RFC-8259 JSON-safe values."""
    if _depth > 24:
        return "<max_depth_truncated>"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if _depth == 0 and (
        (topic_spec is not None and topic_spec.summarize_kind == "compressed_image")
        or not isinstance(value, (Mapping, list, tuple, deque, bytes, bytearray, memoryview))
    ):
        extracted = _extract_compressed_image_fields(value)
        if extracted is not None:
            fmt_val, raw_img = extracted
            return {
                "format": fmt_val,
                "byte_len": len(raw_img),
                "sha256": hashlib.sha256(raw_img).hexdigest(),
            }

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return {
            "byte_len": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    if isinstance(value, array.array) and value.typecode in ("b", "B"):
        raw_arr = bytes(value)
        return {
            "byte_len": len(raw_arr),
            "sha256": hashlib.sha256(raw_arr).hexdigest(),
        }
    if isinstance(value, Mapping):
        return {
            str(k): sanitize_payload(v, _depth=_depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, deque)):
        return [sanitize_payload(item, _depth=_depth + 1) for item in value]
    if _ros_msg_to_dict is not None:
        try:
            converted = _ros_msg_to_dict(value)
            return sanitize_payload(converted, _depth=_depth + 1)
        except Exception:
            pass
    try:
        obj_vars = vars(value)
    except TypeError:
        return str(value)
    return {
        str(k): sanitize_payload(v, _depth=_depth + 1)
        for k, v in obj_vars.items()
        if not str(k).startswith("_")
    }
