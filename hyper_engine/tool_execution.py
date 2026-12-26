"""Tool execution metadata and dispatch.

Two responsibilities:
1. Resource declarations: how each tool reads and writes the session hypergraph, so the scheduling layer can decide concurrency/barrier policies
   (aligned with iGraph's convention that "unclassified tools execute behind a barrier").
2. Pure-computation dispatch: routes compute-class tools to HyperCompute; session-level write tools
   (load/clear/load_dataset) are handled by the app layer and are not executed here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from hyper_engine.compute import TOOL_METHODS
from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.tool_catalog import tool_names

# Session-level tools (read/write session state): handled by the app layer; dispatch does not execute them directly.
SESSION_LAYER_TOOLS = {"load_hypergraph", "clear_hypergraph", "load_dataset", "list_datasets"}

# Service-level tools: require user_id / asynchronous job orchestration and are handled by the service layer (not pure computation).
SERVICE_LAYER_TOOLS = {
    "train_hypergraph_model",
    "infer_hypergraph_model",
    "list_models",
    "delete_model",
    "list_builtin_datasets",
}

# Set of tools managed by the engine itself and not included in compute.TOOL_METHODS.
ENGINE_MANAGED_TOOLS = SESSION_LAYER_TOOLS | SERVICE_LAYER_TOOLS

# Explicit resource declarations; unlisted tools execute behind a barrier (conservative policy).
_EXECUTION_METADATA: Dict[str, Dict[str, Any]] = {
    # data
    "load_hypergraph": {"writes_session": True, "requires_hypergraph": False},
    "clear_hypergraph": {"writes_session": True, "requires_hypergraph": False},
    "get_hypergraph_info": {"writes_session": False, "requires_hypergraph": True},
    # structure
    "compute_node_degrees": {"writes_session": False, "requires_hypergraph": True},
    "compute_hyperedge_cardinalities": {"writes_session": False, "requires_hypergraph": True},
    "find_s_connected_components": {"writes_session": False, "requires_hypergraph": True},
    "get_hyperedge_members": {"writes_session": False, "requires_hypergraph": True},
    "get_node_hyperedges": {"writes_session": False, "requires_hypergraph": True},
    "find_isolated_nodes": {"writes_session": False, "requires_hypergraph": True},
    # transform
    "to_clique_graph": {"writes_session": False, "requires_hypergraph": True},
    "to_star_graph": {"writes_session": False, "requires_hypergraph": True},
    # centrality
    "compute_centrality": {"writes_session": False, "requires_hypergraph": True},
    "compute_hypergraph_pagerank": {"writes_session": False, "requires_hypergraph": True},
    # community
    "detect_communities": {"writes_session": False, "requires_hypergraph": True},
    # path
    "shortest_path": {"writes_session": False, "requires_hypergraph": True},
    "average_shortest_path_length": {"writes_session": False, "requires_hypergraph": True},
    # similarity
    "hyperedge_similarity": {"writes_session": False, "requires_hypergraph": True},
    "node_similarity": {"writes_session": False, "requires_hypergraph": True},
    # dataset
    "list_datasets": {"writes_session": False, "requires_hypergraph": False},
    "load_dataset": {"writes_session": True, "requires_hypergraph": False},
    # hypergraph ML
    "train_hypergraph_model": {"writes_session": False, "requires_hypergraph": True},
    "infer_hypergraph_model": {"writes_session": False, "requires_hypergraph": True},
    "list_models": {"writes_session": False, "requires_hypergraph": False},
    "delete_model": {"writes_session": False, "requires_hypergraph": False},
    "list_builtin_datasets": {"writes_session": False, "requires_hypergraph": False},
}


def get_tool_execution_metadata(name: str) -> Dict[str, Any]:
    """Return the tool's resource declaration; unclassified tools execute behind a barrier."""
    meta = _EXECUTION_METADATA.get(name)
    if meta is None:
        return {
            "reads_session": True,
            "writes_session": True,
            "requires_hypergraph": True,
            "unknown": True,
        }
    return {
        "reads_session": True,
        "writes_session": bool(meta.get("writes_session", False)),
        "requires_hypergraph": bool(meta.get("requires_hypergraph", False)),
        "unknown": False,
    }


def is_session_layer_tool(name: str) -> bool:
    return name in SESSION_LAYER_TOOLS


def is_service_layer_tool(name: str) -> bool:
    return name in SERVICE_LAYER_TOOLS


def is_compute_tool(name: str) -> bool:
    return name in TOOL_METHODS


def validate_catalog() -> List[str]:
    """Validate registration consistency between catalog and compute; return a list of problems."""
    problems: List[str] = []
    for name in tool_names():
        if name in ENGINE_MANAGED_TOOLS:
            continue
        if name not in TOOL_METHODS:
            problems.append(f"catalog 声明了 {name}，但 compute.TOOL_METHODS 未实现")
    for name in TOOL_METHODS:
        if name not in set(tool_names()):
            problems.append(f"compute 实现了 {name}，但 catalog 未声明")
    return problems


def dispatch_compute(
    tool_name: str, hypergraph: Optional[HyperGraphData], arguments: Optional[dict] = None
) -> Dict[str, Any]:
    """Execute a pure-computation tool."""
    method = TOOL_METHODS.get(tool_name)
    if method is None:
        return {
            "success": False,
            "error": f"工具 {tool_name} 不是纯计算工具（或未实现）",
        }
    try:
        return method(hypergraph, arguments or {})
    except Exception as exc:  # noqa: BLE001 - uniformly convert errors into structured errors returned to the LLM
        return {"success": False, "error": f"{tool_name} 执行失败: {exc}"}
