"""HypergraphAgent MCP service package.

Dynamically register the engine's tool catalog (SSOT) as MCP tools and forward calls to the engine HTTP API.
The MCP layer contains no business logic; it is just "catalog + forwarding + result shaping".
"""

from __future__ import annotations

from mcp_service.bridge import HyperMCPBridge, build_mcp_server

__all__ = ["HyperMCPBridge", "build_mcp_server"]
