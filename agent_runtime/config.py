"""Agent Runtime 配置（环境变量解析，轻量本地优先）。

Agent Runtime 只拥有"会话 + 智能体循环"两件事，不拥有超图数据与用户身份：
超图数据经工具桥转发给 HyperEngine，用户/会话标识由调用方注入。
因此这里只解析模型网关、循环上限、工具模式等运行参数。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from hyper_engine import paths
from hyper_engine.env import engine_host, engine_port


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AgentRuntimeConfig:
    # 服务
    host: str
    port: int
    engine_url: str
    # 模型网关（OpenAI 兼容）
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    temperature: float
    request_timeout: float
    # 循环
    max_steps: int
    tool_mode: str  # native | text
    # 身份（同一次运行内所有工具调用共享）
    user_id: str
    session_id: str
    # 记忆
    memory_root: Path

    @classmethod
    def from_env(cls) -> "AgentRuntimeConfig":
        return cls(
            host=os.getenv("AGENT_RUNTIME_HOST", "127.0.0.1"),
            port=_env_int("AGENT_RUNTIME_PORT", 21120),
            engine_url=os.getenv(
                "HYPER_ENGINE_URL", f"http://{engine_host()}:{engine_port()}"
            ).rstrip("/"),
            llm_base_url=os.getenv("HYPER_LLM_BASE_URL", "").strip(),
            llm_api_key=os.getenv("HYPER_LLM_API_KEY", "").strip(),
            llm_model=os.getenv("HYPER_LLM_MODEL", "qwen2.5-7b-instruct").strip(),
            temperature=_env_float("HYPER_AGENT_TEMPERATURE", 0.2),
            request_timeout=_env_float("HYPER_AGENT_REQUEST_TIMEOUT", 180.0),
            max_steps=_env_int("HYPER_AGENT_MAX_STEPS", 8),
            tool_mode=os.getenv("HYPER_AGENT_TOOL_MODE", "native").strip().lower() or "native",
            user_id=os.getenv("HYPER_AGENT_USER_ID", "agent").strip() or "agent",
            session_id=os.getenv("HYPER_AGENT_SESSION_ID", "agent-default").strip()
            or "agent-default",
            memory_root=Path(
                os.getenv(
                    "HYPER_AGENT_MEMORY_ROOT",
                    str(paths.data_root() / "agent_runtime" / "memory"),
                )
            )
            .expanduser()
            .resolve(),
        )

    @property
    def native_tools(self) -> bool:
        return self.tool_mode != "text"
