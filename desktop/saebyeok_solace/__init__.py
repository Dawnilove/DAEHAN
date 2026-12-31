# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""DAEHAN Solace (撫民) — Local AI Desktop Companion for HPE-BrainOS."""
from __future__ import annotations

__version__ = "3.2.0"
APP_ID = "org.blackbuddle.saebyeok.solace"
APP_TITLE = "DAEHAN Solace"
APP_SUBTITLE = "撫民"
REDACTED_MASK = "••••"
DEFAULT_BRIDGE_URL = "http://127.0.0.1:8080"
DEFAULT_HMAC_KEY_PATH = "~/.config/daehan/gate_hmac.key"

__all__ = [
    "__version__",
    "APP_ID",
    "APP_TITLE",
    "APP_SUBTITLE",
    "REDACTED_MASK",
    "DEFAULT_BRIDGE_URL",
    "DEFAULT_HMAC_KEY_PATH",
]
