"""MCP 服务入口（stdio 传输）。

运行：
    python -m mcp_service

该进程通过 stdio 与 MCP 客户端（如 IDE / Agent 运行时）通信，把所有工具调用
转发到已启动的 HyperEngine HTTP 服务（默认 http://127.0.0.1:21121）。
请先用 ``python -m hyper_engine api`` 启动引擎。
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
