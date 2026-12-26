"""MCP service entry point (stdio transport).

Run:
    python -m mcp_service

This process communicates with MCP clients (such as IDEs or Agent runtimes) over stdio and forwards all tool calls
to a running HyperEngine HTTP service (default http://127.0.0.1:21121).
Start the engine first with ``python -m hyper_engine api``.
"""

from __future__ import annotations

import anyio
from mcp.server import stdio

from hyper_engine.env import load_environment
from mcp_service.bridge import HyperMCPBridge, build_mcp_server


async def _serve() -> None:
    bridge = HyperMCPBridge()
    server = build_mcp_server(bridge)
    try:
        async with stdio.stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        await bridge.aclose()


def run() -> None:
    load_environment()
    anyio.run(_serve)


if __name__ == "__main__":
    run()
