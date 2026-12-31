#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone ExecStartPre and CLI entrypoint for chrony (< 10.0 ms) clock gate.

Re-exports pure parser and evaluation helpers from `saebyeok_ai_gate.clock_guard`
so both `ExecStartPre=.../check_chrony_gate.py` and direct unit tests work out of
the box without installation.
"""
from __future__ import annotations

from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from saebyeok_ai_gate.clock_guard import (  # noqa: E402
    DEFAULT_CHRONY_MONITOR_INTERVAL_S,
    DEFAULT_MAX_CLOCK_BOUND_MS,
    EXIT_CLOCK_UNSYNCED,
    MAX_VALID_STRATUM,
    MIN_VALID_STRATUM,
    ChronyCheckResult,
    ChronyGateError,
    ChronyParseError,
    ChronyRuntimeMonitor,
    ChronyTrackingRecord,
    build_arg_parser,
    check_chrony_sync,
    evaluate_chrony_gate,
    main,
    parse_chrony_tracking_csv,
    run_chronyc_tracking_csv,
)

__all__ = [
    "ChronyCheckResult",
    "ChronyGateError",
    "ChronyParseError",
    "ChronyRuntimeMonitor",
    "ChronyTrackingRecord",
    "DEFAULT_CHRONY_MONITOR_INTERVAL_S",
    "DEFAULT_MAX_CLOCK_BOUND_MS",
    "EXIT_CLOCK_UNSYNCED",
    "MAX_VALID_STRATUM",
    "MIN_VALID_STRATUM",
    "build_arg_parser",
    "check_chrony_sync",
    "evaluate_chrony_gate",
    "main",
    "parse_chrony_tracking_csv",
    "run_chronyc_tracking_csv",
]

if __name__ == "__main__":
    raise SystemExit(main())
