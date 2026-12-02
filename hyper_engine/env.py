"""环境加载与轻量配置校验。

刻意保持零重依赖：只做 .env 加载和关键路径创建，不引入 pydantic-settings。
"""

from __future__ import annotations

import os
from pathlib import Path

from hyper_engine import paths

_ENV_LOADED = False


def load_environment() -> None:
    """按需加载 .env（不覆盖已存在的环境变量）。"""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except Exception:  # pragma: no cover - dotenv 缺失时静默降级
        pass
    _ENV_LOADED = True


def ensure_data_layout() -> None:
    """创建数据根目录骨架，幂等。"""
    paths.ensure_dir(paths.global_datasets_dir())


def engine_host() -> str:
    return os.getenv("HYPER_ENGINE_HOST", "127.0.0.1")


def engine_port() -> int:
    return int(os.getenv("HYPER_ENGINE_PORT", "21121"))


def engine_api_key() -> str:
    """引擎访问令牌（可选）。

    留空表示不鉴权（仅适合本机/可信内网）；一旦设置，所有 HTTP 接口
    都需要携带同一令牌（`X-API-Key` 或 `Authorization: Bearer`），
    这是把服务暴露到外网时的最低安全要求。
    """
    return os.getenv("HYPER_ENGINE_API_KEY", "").strip()


def mcp_port() -> int:
    return int(os.getenv("HYPER_MCP_PORT", "21122"))


def job_progress_db() -> Path:
    return paths.data_root() / "progress.sqlite3"
