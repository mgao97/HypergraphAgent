"""End-to-end HypergraphAgent demo (no LLM required).

This is the source-checkout wrapper around :mod:`agent_runtime.demo`.
Installed users can run the same demo with ``hyperagent demo``.

Usage:
    # Start the engine first
    hyperagent api

    # Then run this demo
    python scripts/demo_hyperagent.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_runtime.demo import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
