"""HypergraphAgent Agent Runtime.

An agent runtime for hypergraph data: it hands HyperEngine's tool capabilities to an LLM for orchestration.
It publicly exposes only the assembly entry points (``create_agent`` / ``run_query``) and core types;
the rest (gateway, tool bridge, loop, memory) can be imported from submodules as needed.
"""

from __future__ import annotations

from agent_runtime.agent import HypergraphAgent
from agent_runtime.config import AgentRuntimeConfig
from agent_runtime.memory import ConversationMemory
from agent_runtime.model_gateway import ModelGateway, ModelReply, ToolCall
from agent_runtime.runner import create_agent, run_query
from agent_runtime.tool_bridge import ToolBridge

__all__ = [
    "HypergraphAgent",
    "AgentRuntimeConfig",
    "ConversationMemory",
    "ModelGateway",
    "ModelReply",
    "ToolCall",
    "ToolBridge",
    "create_agent",
    "run_query",
]
