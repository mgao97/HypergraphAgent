"""MCP service configuration (parsed from environment variables, kept lightweight)."""

from __future__ import annotations

import os

from hyper_engine.env import engine_host, engine_port


def engine_url() -> str:
    """Base URL of the engine HTTP API."""
    return os.getenv("HYPER_ENGINE_URL", f"http://{engine_host()}:{engine_port()}").rstrip("/")


def mcp_user_id() -> str:
    """User identifier used by the MCP connection."""
    return os.getenv("HYPER_MCP_USER_ID", "mcp")


def mcp_session_id() -> str:
    """Session identifier bound to the MCP connection (shared by all tool calls in the same process)."""
    return os.getenv("HYPER_MCP_SESSION_ID", "mcp-default")


def job_wait_timeout() -> float:
    """Maximum wait time for asynchronous job polling (seconds)."""
    try:
        return float(os.getenv("HYPER_MCP_JOB_TIMEOUT", "600"))
    except (TypeError, ValueError):
        return 600.0
