"""HypergraphAgent command-line entry point.

Usage:
    python -m hyper_engine api            # Start the HTTP engine service
    python -m hyper_engine mcp            # Start the MCP service (stdio transport)
    python -m hyper_engine agent [args...] # Start the Agent Runtime (pass through to agent_runtime)
"""

from __future__ import annotations

import sys


def _usage() -> None:
    print(__doc__)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _usage()
        return 2

    command = args[0]
    if command == "api":
        from hyper_engine.server import run

        run()
        return 0
    if command == "mcp":
        from mcp_service.server import run as run_mcp

        run_mcp()
        return 0
    if command == "agent":
        from agent_runtime.__main__ import main as run_agent

        return run_agent(args[1:])

    _usage()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
