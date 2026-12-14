"""HypergraphAgent MCP 服务包。

把引擎的 tool catalog（SSOT）动态注册为 MCP 工具，并把调用转发到引擎 HTTP API。
MCP 层不含业务逻辑，只是"目录 + 转发 + 结果整形"。
"""

from __future__ import annotations

from mcp_service.bridge import HyperMCPBridge, build_mcp_server

__all__ = ["HyperMCPBridge", "build_mcp_server"]
