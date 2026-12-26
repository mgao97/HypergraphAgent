"""High-level assembly and invocation entry points for Agent Runtime.

Assemble the configuration, model gateway, tool bridge, and memory into a runnable ``HypergraphAgent``,
and expose a minimal public API: ``create_agent`` / ``run_query``.
"""

from __future__ import annotations

from typing import Optional

from agent_runtime.agent import EventHook, HypergraphAgent
from agent_runtime.config import AgentRuntimeConfig
from agent_runtime.memory import ConversationMemory
from agent_runtime.model_gateway import ModelGateway
from agent_runtime.tool_bridge import ToolBridge
from hyper_engine.env import load_environment
from mcp_service.client import EngineClient


def create_agent(
    config: Optional[AgentRuntimeConfig] = None,
    *,
    gateway: Optional[ModelGateway] = None,
    bridge: Optional[ToolBridge] = None,
    memory: Optional[ConversationMemory] = None,
) -> HypergraphAgent:
    """Assemble a HypergraphAgent from configuration (dependencies are injectable for easy test substitution)."""
    load_environment()
    cfg = config or AgentRuntimeConfig.from_env()

    gw = gateway or ModelGateway(
        model=cfg.llm_model,
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        temperature=cfg.temperature,
        timeout=cfg.request_timeout,
    )
    if bridge is None:
        client = EngineClient(
            cfg.engine_url, user_id=cfg.user_id, session_id=cfg.session_id
        )
        bridge = ToolBridge(client, session_id=cfg.session_id)
    mem = memory or ConversationMemory(
        path=cfg.memory_root / f"{cfg.user_id}__{cfg.session_id}.json"
    )
    return HypergraphAgent(config=cfg, gateway=gw, bridge=bridge, memory=mem)


async def run_query(
    query: str,
    *,
    config: Optional[AgentRuntimeConfig] = None,
    on_event: Optional[EventHook] = None,
) -> dict:
    """One-shot query: assemble the Agent, run it, and close it."""
    agent = create_agent(config)
    try:
        return await agent.run(query, on_event=on_event)
    finally:
        await agent.aclose()
