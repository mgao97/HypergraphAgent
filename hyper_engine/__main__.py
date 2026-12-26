"""HypergraphAgent command-line entry point.

Usage:
    python -m hyper_engine api            # Start the HTTP engine service
    python -m hyper_engine mcp            # Start the MCP service (stdio transport)
    python -m hyper_engine agent [args...] # Start the Agent Runtime (pass through to agent_runtime)
    python -m hyper_engine init [--force] # Create a starter .env in the current directory
    python -m hyper_engine demo           # Run the no-LLM end-to-end demo
"""

from __future__ import annotations

import sys
from pathlib import Path


def _usage() -> None:
    print(__doc__)


def _init_env(args: list[str]) -> int:
    """Create a starter .env file in the current working directory."""
    from hyper_engine.env_template import DEFAULT_ENV_TEMPLATE

    target = Path.cwd() / ".env"
    if target.exists() and "--force" not in args:
        print(f"{target} already exists. Edit it, or rerun with --force to overwrite it.")
        return 1
    target.write_text(DEFAULT_ENV_TEMPLATE, encoding="utf-8")
    print(f"Created {target}. Edit HYPER_LLM_* to configure your model gateway.")
    return 0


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
    if command == "init":
        return _init_env(args[1:])
    if command == "demo":
        from agent_runtime.demo import main as run_demo

        return run_demo()

    _usage()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
