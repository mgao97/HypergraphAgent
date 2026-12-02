"""MCP 服务配置（从环境变量解析，保持轻量）。"""

from __future__ import annotations

import os

from hyper_engine.env import engine_host, engine_port


def engine_url() -> str:
    """引擎 HTTP 基地址。"""
    return os.getenv("HYPER_ENGINE_URL", f"http://{engine_host()}:{engine_port()}").rstrip("/")


def mcp_user_id() -> str:
    """MCP 连接使用的用户标识。"""
    return os.getenv("HYPER_MCP_USER_ID", "mcp")


def mcp_session_id() -> str:
    """MCP 连接绑定的会话标识（同一进程内所有工具调用共享）。"""
    return os.getenv("HYPER_MCP_SESSION_ID", "mcp-default")


def job_wait_timeout() -> float:
    """异步作业轮询等待上限（秒）。"""
    try:
        return float(os.getenv("HYPER_MCP_JOB_TIMEOUT", "600"))
    except (TypeError, ValueError):
        return 600.0
