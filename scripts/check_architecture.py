#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Compatibility architecture verification entrypoint delegating to `t0_boundary_check.py`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t0_boundary_check import (  # noqa: E402
    ALLOWED_CRATE_DEPS,
    ALLOWED_UNSAFE_FILES,
    BANNED_CORE_IO_PATTERNS,
    BANNED_PROD_HOST_LITERALS,
    BANNED_SAEBYEOKD_NET_PATTERNS,
    BANNED_SHELL_PATTERNS,
    EXPECTED_WORKSPACE_CRATES,
    FORBIDDEN_UNSAFE_CRATES,
    LEAK_PATTERNS,
    PURE_CORE_CRATES,
    RETIRED_FORMAT_PATTERN,
    main,
)

__all__ = [
    "ALLOWED_CRATE_DEPS",
    "ALLOWED_UNSAFE_FILES",
    "BANNED_CORE_IO_PATTERNS",
    "BANNED_PROD_HOST_LITERALS",
    "BANNED_SAEBYEOKD_NET_PATTERNS",
    "BANNED_SHELL_PATTERNS",
    "EXPECTED_WORKSPACE_CRATES",
    "FORBIDDEN_UNSAFE_CRATES",
    "LEAK_PATTERNS",
    "PURE_CORE_CRATES",
    "RETIRED_FORMAT_PATTERN",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
