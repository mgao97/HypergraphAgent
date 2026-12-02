"""工具执行元数据与分发。

两个职责：
1. 资源声明：每个工具读写会话超图的方式，供调度层决定并发/屏障策略
   （对齐 iGraph「未经分类的工具按屏障执行」的约定）。
2. 纯计算分发：把 compute 类工具路由到 HyperCompute；会话级写入工具
   （load/clear/load_dataset）由 app 层负责，不在此执行。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from hyper_engine.compute import TOOL_METHODS
from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.tool_catalog import tool_names

# 会话级（读写会话状态）工具：由 app 层处理，dispatch 不直接执行。
SESSION_LAYER_TOOLS = {"load_hypergraph", "clear_hypergraph", "load_dataset", "list_datasets"}

# 服务级工具：需要 user_id / 异步作业编排，由 service 层处理（非纯计算）。
SERVICE_LAYER_TOOLS = {
    "train_hypergraph_model",
    "infer_hypergraph_model",
    "list_models",
    "delete_model",
    "list_builtin_datasets",
}

# 由引擎自身管理、不进入 compute.TOOL_METHODS 的工具集合。
ENGINE_MANAGED_TOOLS = SESSION_LAYER_TOOLS | SERVICE_LAYER_TOOLS

# 显式资源声明；未列出的工具按屏障执行（保守策略）。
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
    """返回工具的资源声明；未分类的工具按屏障执行。"""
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
    """校验 catalog 与 compute 的注册一致性，返回问题列表。"""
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
    """执行一个纯计算类工具。"""
    method = TOOL_METHODS.get(tool_name)
    if method is None:
        return {
            "success": False,
            "error": f"工具 {tool_name} 不是纯计算工具（或未实现）",
        }
    try:
        return method(hypergraph, arguments or {})
    except Exception as exc:  # noqa: BLE001 - 统一转成结构化错误返回给 LLM
        return {"success": False, "error": f"{tool_name} 执行失败: {exc}"}
