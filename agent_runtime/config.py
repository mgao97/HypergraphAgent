"""Agent Runtime configuration (environment-variable parsing, lightweight and local-first).

Agent Runtime owns only "session + agent loop", not hypergraph data or user identity:
hypergraph data is forwarded to HyperEngine through the tool bridge, while user/session identifiers are injected by the caller.
Therefore, only runtime parameters such as the model gateway, loop limit, and tool mode are parsed here.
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
    # Service
    host: str
    port: int
    engine_url: str
    # Model gateway (OpenAI-compatible)
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    temperature: float
    request_timeout: float
    # Loop
    max_steps: int
    tool_mode: str  # native | text
    # Identity (shared by all tool calls within a single run)
    user_id: str
    session_id: str
    # Memory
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
