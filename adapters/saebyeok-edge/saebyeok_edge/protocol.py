# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible facade re-exporting layered L3 contract, codec, shield, model pin, and backends."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import importlib
from typing import Any, Callable

from saebyeok_edge.codec import (
    decode_b64_strict as _decode_b64_strict,
    decompress_zlib_bounded as _decompress_zlib_bounded,
    parse_infer_request_bytes,
    parse_optional_camera_fl as _parse_optional_camera_fl,
    parse_optional_se3 as _parse_optional_se3,
)
from saebyeok_edge.contract import (
    ALLOWED_ENCODINGS,
    ALLOWED_OBJECT_KEYS,
    ALLOWED_REQUEST_KEYS,
    ALLOWED_RESPONSE_KEYS,
    CAPTURE_STAMP_ECHO_TOLERANCE_S,
    DEFAULT_MODEL_ID,
    DEFAULT_SOURCE_ID,
    DEFAULT_STAMP_TTL_S,
    ENCODING_JPEG,
    ENCODING_MONO_ZLIB,
    ENCODING_RGB_ZLIB,
    FORBIDDEN_COMMAND_KEYS,
    MAX_COORD_ABS_M,
    MAX_DECOMPRESSED_IMAGE_BYTES,
    MAX_FOOTPRINT_POINTS,
    MAX_IMAGE_DIM_PX,
    MAX_JSON_DEPTH,
    MAX_OBJECTS,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    MAX_SERVER_INFER_MS,
    MAX_STRING_LEN,
    MIN_FOOTPRINT_POINTS,
    BackendUnavailableError,
    EdgeContractError,
    EdgeInferRequest,
    EdgeInferResponse,
    EdgeObject,
    ForbiddenCommandError,
    InferenceBackend,
    ModelPinError,
    PayloadTooLargeError,
    ResponseShieldError,
    VerifiedModelPin,
    scale_bbox_to_source,
)
from saebyeok_edge.model_pin import (
    load_and_verify_manifest,
    read_pinned_bytes,
    verify_onnx_sha256_pin,
)
from saebyeok_edge.shield import (
    scan_forbidden_keys,
    serialize_infer_response,
    validate_edge_wire_response,
    validate_object_mapping as _validate_object_mapping,
)


class NullInferenceBackend:
    """Zero-dependency stdlib dry-run backend returning static obstacle tuples."""

    def __init__(self, static_objects: Iterable[EdgeObject] = ()) -> None:
        self._objects = tuple(static_objects)

    def infer(self, request: EdgeInferRequest) -> Sequence[EdgeObject]:
        del request
        return self._objects


class OnnxRuntimeBackend:
    """Optional ONNX Runtime GPU/CPU backend port (single-read SHA-256 verified, fail-closed pipeline)."""

    def __init__(
        self,
        model_pin: VerifiedModelPin,
        *,
        providers: Sequence[str] = ("CUDAExecutionProvider",),
        postprocess_fn: Callable[[Any, EdgeInferRequest], Sequence[EdgeObject]],
        preprocess_fn: Callable[[EdgeInferRequest], Mapping[str, Any]],
    ) -> None:
        if preprocess_fn is None or postprocess_fn is None:
            raise ValueError("OnnxRuntimeBackend requires explicit preprocess_fn and postprocess_fn")

        onnx_bytes = read_pinned_bytes(
            model_pin.onnx_path,
            model_pin.onnx_sha256,
            label="ONNX model",
        )
        self.model_pin = VerifiedModelPin(
            model_id=model_pin.model_id,
            onnx_path=model_pin.onnx_path,
            onnx_sha256=model_pin.onnx_sha256,
            engine_path=model_pin.engine_path,
            engine_sha256=model_pin.engine_sha256,
        )
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError as exc:
            raise BackendUnavailableError("onnxruntime is not installed") from exc

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            onnx_bytes,
            sess_options=sess_opts,
            providers=list(providers),
        )
        self._preprocess_fn = preprocess_fn
        self._postprocess_fn = postprocess_fn

    def infer(self, request: EdgeInferRequest) -> Sequence[EdgeObject]:
        feeds = dict(self._preprocess_fn(request))
        outputs = self._session.run(None, feeds)
        return self._postprocess_fn(outputs, request)


class TensorRTBackend:
    """Optional TensorRT FP16 Tier-0 backend port (single-read SHA-256 verified, fail-closed runner)."""

    def __init__(
        self,
        model_pin: VerifiedModelPin,
        *,
        runner_fn: Callable[[Any, EdgeInferRequest], Sequence[EdgeObject]],
    ) -> None:
        if runner_fn is None:
            raise ValueError("TensorRTBackend requires an explicit runner_fn")
        if model_pin.engine_path is None or model_pin.engine_sha256 is None:
            raise ModelPinError("TensorRTBackend requires both engine_path and engine_sha256 in VerifiedModelPin")

        _ = read_pinned_bytes(
            model_pin.onnx_path,
            model_pin.onnx_sha256,
            label="ONNX model",
        )
        engine_bytes = read_pinned_bytes(
            model_pin.engine_path,
            model_pin.engine_sha256,
            label="TensorRT engine",
        )
        self.model_pin = model_pin
        try:
            trt = importlib.import_module("tensorrt")
        except ImportError as exc:
            raise BackendUnavailableError("tensorrt is not installed") from exc

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self._engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self._engine is None:
            raise BackendUnavailableError("failed to deserialize TensorRT engine")
        self._context = self._engine.create_execution_context()
        self._runner_fn = runner_fn

    def infer(self, request: EdgeInferRequest) -> Sequence[EdgeObject]:
        return self._runner_fn(self._context, request)


__all__ = [
    "ALLOWED_ENCODINGS",
    "ALLOWED_OBJECT_KEYS",
    "ALLOWED_REQUEST_KEYS",
    "ALLOWED_RESPONSE_KEYS",
    "BackendUnavailableError",
    "CAPTURE_STAMP_ECHO_TOLERANCE_S",
    "DEFAULT_MODEL_ID",
    "DEFAULT_SOURCE_ID",
    "DEFAULT_STAMP_TTL_S",
    "ENCODING_JPEG",
    "ENCODING_MONO_ZLIB",
    "ENCODING_RGB_ZLIB",
    "EdgeContractError",
    "EdgeInferRequest",
    "EdgeInferResponse",
    "EdgeObject",
    "FORBIDDEN_COMMAND_KEYS",
    "ForbiddenCommandError",
    "InferenceBackend",
    "MAX_COORD_ABS_M",
    "MAX_DECOMPRESSED_IMAGE_BYTES",
    "MAX_FOOTPRINT_POINTS",
    "MAX_IMAGE_DIM_PX",
    "MAX_JSON_DEPTH",
    "MAX_OBJECTS",
    "MAX_REQUEST_BYTES",
    "MAX_RESPONSE_BYTES",
    "MAX_SERVER_INFER_MS",
    "MAX_STRING_LEN",
    "MIN_FOOTPRINT_POINTS",
    "ModelPinError",
    "NullInferenceBackend",
    "OnnxRuntimeBackend",
    "PayloadTooLargeError",
    "ResponseShieldError",
    "TensorRTBackend",
    "VerifiedModelPin",
    "_decode_b64_strict",
    "_decompress_zlib_bounded",
    "_parse_optional_camera_fl",
    "_parse_optional_se3",
    "_validate_object_mapping",
    "load_and_verify_manifest",
    "parse_infer_request_bytes",
    "read_pinned_bytes",
    "scale_bbox_to_source",
    "scan_forbidden_keys",
    "serialize_infer_response",
    "validate_edge_wire_response",
    "verify_onnx_sha256_pin",
]
