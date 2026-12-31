#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""T0 AST static gate enforcing strict read-only ROS 2 invariants on saebyeok_ros2_reader."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET_DIR = ADAPTER_ROOT / "saebyeok_ros2_reader"

GUARD_FILENAME = "readonly_guard.py"
GUARD_CLASS_NAME = "ReadOnlyNode"
GUARD_TRAP_METHODS: frozenset[str] = frozenset(
    {
        "create_publisher",
        "create_client",
        "create_service",
    }
)
GUARD_TRAP_CLASSES: frozenset[str] = frozenset(
    {
        "ActionClient",
        "ActionServer",
    }
)

BANNED_ACTUATION_API_SYMBOLS: frozenset[str] = frozenset(
    {
        "create_publisher",
        "create_client",
        "create_service",
        "ActionClient",
        "ActionServer",
        "publish",
    }
)

BANNED_ACTUATION_STRING_RE: re.Pattern[str] = re.compile(
    r"\b(?:create_publisher|create_client|create_service|ActionClient|ActionServer|publish)\b"
)

BANNED_ALWAYS_SUBSTRINGS: tuple[str, ...] = (
    "cmd_vel",
    "initialpose",
    "estop_reset",
    "ackermann_cmd",
    "joy_vel",
    "twist_mux",
    "joint_trajectory",
    "gripper_cmd",
)

BANNED_TWIST_RE: re.Pattern[str] = re.compile(
    r"(?:^|[^A-Za-z0-9])Twist(?:Stamped)?(?:$|[^A-Za-z0-9])"
)

BANNED_REFLECTION_CALLS: frozenset[str] = frozenset(
    {
        "getattr",
        "setattr",
        "delattr",
        "eval",
        "exec",
        "compile",
        "__import__",
    }
)

FROZEN_ALLOWED_TOPICS: frozenset[str] = frozenset(
    {
        "/robot/safety/state",
        "/robot/link/state",
        "/robot/mission/state",
        "/robot/mission/events",
        "/robot/localization/health",
        "/robot/system_state",
        "/robot/odom",
        "/robot/perception/tracks",
        "/robot/view/image/compressed",
    }
)

_FORBIDDEN_CORE_CRATE_TOKEN = "dae" + "han"


class Ros2ReadOnlyAstVisitor(ast.NodeVisitor):
    """AST visitor blocking actuation APIs, control topics/types, and reflection bypasses."""

    def __init__(self, rel_path: str, *, is_guard_file: bool) -> None:
        self.rel_path = rel_path
        self.is_guard_file = is_guard_file
        self.errors: list[str] = []
        self._class_stack: list[str] = []
        self._func_stack: list[str] = []

    def _record(self, lineno: int, detail: str) -> None:
        self.errors.append(f"[T0-ROS2-RO] {self.rel_path}:{lineno}: {detail}")

    def _in_authorized_guard_trap(self) -> bool:
        if not self.is_guard_file:
            return False
        if (
            self._class_stack == [GUARD_CLASS_NAME]
            and len(self._func_stack) == 1
            and self._func_stack[0] in GUARD_TRAP_METHODS
        ):
            return True
        if (
            len(self._class_stack) == 1
            and self._class_stack[0] in GUARD_TRAP_CLASSES
            and self._func_stack == ["__init__"]
        ):
            return True
        return False

    def _check_always_banned_tokens(self, text: str, lineno: int, ctx: str) -> None:
        lower = text.lower()
        for token in BANNED_ALWAYS_SUBSTRINGS:
            if token in lower:
                self._record(
                    lineno,
                    f"forbidden actuation token {token!r} in {ctx} ({text!r})",
                )
        if BANNED_TWIST_RE.search(text):
            self._record(
                lineno,
                f"forbidden motion message token Twist/TwistStamped in {ctx} ({text!r})",
            )
        if _FORBIDDEN_CORE_CRATE_TOKEN in lower:
            self._record(
                lineno,
                f"forbidden core crate reference in {ctx} ({text!r})",
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_always_banned_tokens(alias.name, node.lineno, "import")
            for part in alias.name.split("."):
                if part in BANNED_ACTUATION_API_SYMBOLS:
                    self._record(node.lineno, f"forbidden actuation import {alias.name!r}")
            if alias.asname:
                self._check_always_banned_tokens(alias.asname, node.lineno, "import alias")
                if alias.asname in BANNED_ACTUATION_API_SYMBOLS:
                    self._record(node.lineno, f"forbidden actuation import alias {alias.asname!r}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            self._check_always_banned_tokens(node.module, node.lineno, "from-import module")
            for part in node.module.split("."):
                if part in BANNED_ACTUATION_API_SYMBOLS:
                    self._record(node.lineno, f"forbidden actuation module {node.module!r}")
        for alias in node.names:
            self._check_always_banned_tokens(alias.name, node.lineno, "from-import symbol")
            if alias.name in BANNED_ACTUATION_API_SYMBOLS:
                self._record(node.lineno, f"forbidden actuation symbol import {alias.name!r}")
            if alias.asname:
                self._check_always_banned_tokens(alias.asname, node.lineno, "from-import alias")
                if alias.asname in BANNED_ACTUATION_API_SYMBOLS:
                    self._record(node.lineno, f"forbidden actuation alias {alias.asname!r}")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._check_always_banned_tokens(node.name, node.lineno, "class definition")
        if node.name in BANNED_ACTUATION_API_SYMBOLS:
            allowed_trap_cls = (
                self.is_guard_file
                and not self._class_stack
                and not self._func_stack
                and node.name in GUARD_TRAP_CLASSES
            )
            if not allowed_trap_cls:
                self._record(
                    node.lineno,
                    f"forbidden actuation class definition {node.name!r} outside {GUARD_FILENAME}",
                )
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._check_always_banned_tokens(node.name, node.lineno, "function definition")
        if node.name in BANNED_ACTUATION_API_SYMBOLS:
            allowed_trap_fn = (
                self.is_guard_file
                and self._class_stack == [GUARD_CLASS_NAME]
                and not self._func_stack
                and node.name in GUARD_TRAP_METHODS
            )
            if not allowed_trap_fn:
                self._record(
                    node.lineno,
                    f"forbidden actuation method definition {node.name!r} outside {GUARD_CLASS_NAME}",
                )

        all_args = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ]
        if node.args.vararg is not None:
            all_args.append(node.args.vararg)
        if node.args.kwarg is not None:
            all_args.append(node.args.kwarg)
        for arg in all_args:
            self._check_always_banned_tokens(arg.arg, arg.lineno, "parameter")
            if arg.arg in BANNED_ACTUATION_API_SYMBOLS:
                self._record(arg.lineno, f"forbidden actuation parameter {arg.arg!r}")

        self._func_stack.append(node.name)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._check_always_banned_tokens(node.attr, node.lineno, "attribute access")
        if node.attr in BANNED_ACTUATION_API_SYMBOLS:
            self._record(
                node.lineno,
                f"banned ROS 2 actuation attribute '.{node.attr}' referenced",
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._check_always_banned_tokens(node.id, node.lineno, "identifier")
        if node.id in BANNED_ACTUATION_API_SYMBOLS:
            self._record(
                node.lineno,
                f"banned ROS 2 actuation symbol {node.id!r} referenced",
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in BANNED_REFLECTION_CALLS:
            self._record(
                node.lineno,
                f"dynamic reflection/execution call '{node.func.id}()' forbidden",
            )
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, (str, bytes)):
            text = (
                node.value.decode("latin-1", errors="replace")
                if isinstance(node.value, bytes)
                else node.value
            )
            self._check_always_banned_tokens(text, node.lineno, "string literal")
            if text.startswith("/robot/") and text not in FROZEN_ALLOWED_TOPICS:
                self._record(
                    node.lineno,
                    f"unapproved /robot/ topic literal {text!r}",
                )
            match = BANNED_ACTUATION_STRING_RE.search(text)
            if match is not None and not self._in_authorized_guard_trap():
                self._record(
                    node.lineno,
                    f"banned ROS 2 actuation symbol {match.group(0)!r} in string literal",
                )
        self.generic_visit(node)


def audit_file(py_path: Path, *, root_dir: Path) -> list[str]:
    """Parse and audit a single Python source file for read-only ROS 2 compliance."""
    rel_path = (
        py_path.relative_to(root_dir).as_posix()
        if py_path.is_relative_to(root_dir)
        else py_path.name
    )
    try:
        source = py_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"[T0-ROS2-RO] {rel_path}:0: failed to read file: {exc}"]

    top_five = "\n".join(source.splitlines()[:5])
    errors: list[str] = []
    if "SPDX-License-Identifier: Apache-2.0" not in top_five:
        errors.append(
            f"[T0-ROS2-RO] {rel_path}:1: missing '# SPDX-License-Identifier: Apache-2.0' in top 5 lines"
        )

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        errors.append(f"[T0-ROS2-RO] {rel_path}:{exc.lineno or 0}: SyntaxError: {exc.msg}")
        return errors

    is_guard = rel_path == GUARD_FILENAME
    visitor = Ros2ReadOnlyAstVisitor(rel_path, is_guard_file=is_guard)
    visitor.visit(tree)
    errors.extend(visitor.errors)
    return errors


def audit_target(target: Path) -> list[str]:
    """Audit a package directory or single Python file; fail closed if empty/missing."""
    if not target.exists():
        return [f"[T0-ROS2-RO] {target}: target path does not exist"]
    if target.is_file():
        return audit_file(target, root_dir=target.parent)

    py_files = sorted(p for p in target.rglob("*.py") if p.is_file())
    if not py_files:
        return [f"[T0-ROS2-RO] {target}: zero Python source files found"]

    all_errors: list[str] = []
    for py_file in py_files:
        all_errors.extend(audit_file(py_file, root_dir=target))
    return all_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="T0 AST static read-only check for saebyeok_ros2_reader"
    )
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=DEFAULT_TARGET_DIR,
        help="Target Python package directory (default: saebyeok_ros2_reader/)",
    )
    args = parser.parse_args(argv)
    errors = audit_target(args.target.resolve())
    if errors:
        print("T0 ROS2 READONLY AST CHECK: FAIL", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"T0 ROS2 READONLY AST CHECK: PASS ({args.target.resolve()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
