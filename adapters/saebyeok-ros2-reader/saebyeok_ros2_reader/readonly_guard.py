# SPDX-License-Identifier: Apache-2.0
"""Runtime actuation lockdown guard and ROS 2 LOCALHOST environment verifier."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import os
import sys
from types import MappingProxyType
from typing import Any, NoReturn

from .topics import TopicSpec, validate_topic

TRAP_EXIT_CODE: int = 77

REQUIRED_ROS2_ENV: Mapping[str, str] = MappingProxyType(
    {
        "ROS_DOMAIN_ID": "0",
        "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
    }
)


class Ros2EnvironmentError(PermissionError, RuntimeError):
    """Raised when mandatory ROS 2 isolation environment variables do not match."""


class ReadOnlyViolationError(PermissionError):
    """Raised when any forbidden ROS 2 actuation primitive is invoked."""


@dataclass(frozen=True, slots=True)
class SubscriptionRecord:
    """Metadata record for an approved read-only subscription."""

    spec: TopicSpec
    msg_type: Any
    callback: Callable[[Any], None]
    qos_profile: Any
    backend_handle: Any = None


def verify_ros2_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Fail closed unless isolated domain, CycloneDDS, and LOCALHOST discovery are locked."""
    source = os.environ if env is None else env
    mismatches: list[str] = []
    verified: dict[str, str] = {}
    for key, expected in REQUIRED_ROS2_ENV.items():
        actual = source.get(key)
        if actual != expected:
            mismatches.append(f"{key}={actual!r} (expected {expected!r})")
        else:
            verified[key] = actual
    if mismatches:
        joined = ", ".join(mismatches)
        raise Ros2EnvironmentError(
            f"ROS 2 read-only isolation environment check failed: {joined}"
        )
    return verified


def _trigger_actuation_trap(operation: str, *, hard_exit: bool) -> NoReturn:
    message = f"[SAEBYEOK-RO-TRAP] ReadOnlyNode blocked forbidden ROS 2 call: {operation}"
    try:
        sys.stderr.write(message + "\n")
        sys.stderr.flush()
    except OSError:
        pass
    if hard_exit:
        os._exit(TRAP_EXIT_CODE)
    raise ReadOnlyViolationError(message)


class ReadOnlyNode:
    """Strict read-only ROS 2 node wrapper with zero actuation capability."""

    def __init__(
        self,
        node_name: str = "saebyeok_ros2_reader",
        *,
        backend_node: Any = None,
        hard_exit: bool = False,
        verify_env: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(node_name, str) or not node_name.strip():
            raise ValueError("node_name must be a non-empty string")
        if verify_env:
            self._verified_env = verify_ros2_environment(env)
        else:
            self._verified_env = dict(REQUIRED_ROS2_ENV)
        self._node_name = node_name.strip()
        self._backend_node = backend_node
        self._hard_exit = bool(hard_exit)
        self._subscriptions: dict[str, SubscriptionRecord] = {}

    @property
    def node_name(self) -> str:
        return self._node_name

    @property
    def hard_exit(self) -> bool:
        return self._hard_exit

    @property
    def verified_env(self) -> dict[str, str]:
        return dict(self._verified_env)

    @property
    def subscribed_topics(self) -> tuple[str, ...]:
        return tuple(self._subscriptions.keys())

    @property
    def raw_backend_node(self) -> Any:
        return self._backend_node

    def create_subscription(
        self,
        msg_type: Any,
        topic: str,
        callback: Callable[[Any], None],
        qos_profile: Any = 10,
        *args: Any,
        **kwargs: Any,
    ) -> SubscriptionRecord:
        spec = validate_topic(topic)
        if not callable(callback):
            raise TypeError("Subscription callback must be callable")
        backend_handle: Any = None
        if self._backend_node is not None:
            backend_handle = self._backend_node.create_subscription(
                msg_type,
                spec.topic,
                callback,
                qos_profile,
                *args,
                **kwargs,
            )
        record = SubscriptionRecord(
            spec=spec,
            msg_type=msg_type,
            callback=callback,
            qos_profile=qos_profile,
            backend_handle=backend_handle,
        )
        self._subscriptions[spec.topic] = record
        return record

    def create_publisher(self, *args: Any, **kwargs: Any) -> NoReturn:
        _trigger_actuation_trap("create_publisher", hard_exit=self._hard_exit)

    def create_client(self, *args: Any, **kwargs: Any) -> NoReturn:
        _trigger_actuation_trap("create_client", hard_exit=self._hard_exit)

    def create_service(self, *args: Any, **kwargs: Any) -> NoReturn:
        _trigger_actuation_trap("create_service", hard_exit=self._hard_exit)

    def destroy_node(self) -> None:
        self._subscriptions.clear()
        if self._backend_node is not None:
            self._backend_node.destroy_node()
            self._backend_node = None


class ActionClient:
    """Hard trap blocking any ROS 2 action client construction."""

    def __init__(self, *args: Any, hard_exit: bool = False, **kwargs: Any) -> None:
        _trigger_actuation_trap("ActionClient", hard_exit=hard_exit)


class ActionServer:
    """Hard trap blocking any ROS 2 action server construction."""

    def __init__(self, *args: Any, hard_exit: bool = False, **kwargs: Any) -> None:
        _trigger_actuation_trap("ActionServer", hard_exit=hard_exit)


def create_live_readonly_node(
    node_name: str = "saebyeok_ros2_reader",
    *,
    hard_exit: bool = True,
    env: Mapping[str, str] | None = None,
) -> ReadOnlyNode:
    """Create a live rclpy-backed ReadOnlyNode with zero DDS publishers."""
    verified = verify_ros2_environment(env)
    from rclpy.node import Node  # type: ignore[import-not-found]

    raw_node = Node(
        node_name,
        enable_rosout=False,
        start_parameter_services=False,
        enable_logger_service=False,
    )
    try:
        param_pub = raw_node._parameter_event_publisher
        if param_pub is not None:
            raw_node.destroy_publisher(param_pub)
            raw_node._parameter_event_publisher = None
    except AttributeError:
        pass

    return ReadOnlyNode(
        node_name=node_name,
        backend_node=raw_node,
        hard_exit=hard_exit,
        verify_env=True,
        env=verified,
    )
