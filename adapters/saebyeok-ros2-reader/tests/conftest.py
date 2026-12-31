# SPDX-License-Identifier: Apache-2.0
"""Pytest path bootstrap so tests execute cleanly from any working directory."""
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
