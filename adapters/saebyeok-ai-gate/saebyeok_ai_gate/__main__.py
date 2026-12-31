# SPDX-License-Identifier: Apache-2.0
"""Package entrypoint (`python3 -m saebyeok_ai_gate`)."""
from __future__ import annotations

from saebyeok_ai_gate.heartbeat_daemon import main

if __name__ == "__main__":
    raise SystemExit(main())
