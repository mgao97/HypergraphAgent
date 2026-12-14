"""HypergraphAgent Agent Runtime。

面向超图数据的智能体运行时：把 HyperEngine 的工具能力交给大模型编排。
对外只暴露装配入口（``create_agent`` / ``run_query``）与核心类型，
其余（网关、工具桥、循环、记忆）可按需从子模块导入。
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
