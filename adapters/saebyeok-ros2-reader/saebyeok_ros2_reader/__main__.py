# SPDX-License-Identifier: Apache-2.0
"""Package entrypoint (`python3 -m saebyeok_ros2_reader`)."""
from __future__ import annotations

from .reader import main

if __name__ == "__main__":
    raise SystemExit(main())
