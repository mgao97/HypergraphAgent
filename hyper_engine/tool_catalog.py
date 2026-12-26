"""Single source of truth for hypergraph tool specifications (tool catalog, SSOT).

All downstream consumers (MCP registration, Agent tool declarations, execute_tool dispatch) read tool specifications
from here instead of maintaining their own copies.

Each specification:
    {
        "name":        tool name (same as the compute / dispatch method name),
        "description": natural-language description for the LLM (including parameters and returns),
        "inputSchema": JSON Schema (type=object + properties + required),
        "category":    grouping label,
    }

Steps for adding a tool:
  1. Implement the algorithm in hyper_engine/compute.py and register it in TOOL_METHODS;
  2. Append a specification to the end of the TOOLS list in this file;
  3. Declare read/write resources in hyper_engine/tool_execution.py;
  4. Done: MCP registration and Agent tool declarations take effect automatically.
"""

from __future__ import annotations

from typing import Dict, List

TOOLS: List[dict] = [
    # ── data ────────────────────────────────────────────────────────
    {
        "name": "load_hypergraph",
        "description": (
            "从超边列表文本加载超图到当前会话并覆盖原有超图。\n\n"
            "参数:\n"
            "- hyperedge_text: 超边文本，每行一条超边，行内以空格/逗号/Tab 分隔节点，"
            "例如 `A B C` 表示超边 {A,B,C}。\n"
            "- name(可选): 超图名称。\n\n"
            "返回: 加载状态、节点数、超边数与版本号。规模与结构详情请调用 get_hypergraph_info。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "hyperedge_text": {"type": "string", "description": "超边列表文本，每行一条超边"},
                "name": {"type": "string", "description": "超图名称", "default": ""},
            },
            "required": ["hyperedge_text"],
        },
        "category": "data",
    },
    {
        "name": "clear_hypergraph",
        "description": "清空当前会话中的超图数据。\n\n返回: 成功状态与新的版本号。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "data",
    },
    {
        "name": "get_hypergraph_info",
        "description": (
            "获取当前超图的规模与结构概览：节点数、超边数、关联数、稠密度、"
            "度分布统计、关联矩阵元信息等。\n\n返回: JSON 结果。"
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "data",
    },
    # ── structure ───────────────────────────────────────────────────
    {
        "name": "compute_node_degrees",
        "description": (
            "计算节点度 d(v)（节点所属超边数量）的统计分布与度数最高的节点。\n\n"
            "参数:\n- top_k(可选, 默认 10): 返回的最高度节点数。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"top_k": {"type": "integer", "default": 10}},
            "required": [],
        },
        "category": "structure",
    },
    {
        "name": "compute_hyperedge_cardinalities",
        "description": (
            "计算超边度 δ(e)（超边包含的节点数目）的统计分布与基数最大的超边。\n\n"
            "参数:\n- top_k(可选, 默认 10): 返回的最大超边数。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"top_k": {"type": "integer", "default": 10}},
            "required": [],
        },
        "category": "structure",
    },
    {
        "name": "find_s_connected_components",
        "description": (
            "查找 s-连通分量：两个节点至少共享 s 条超边才视为连通。\n\n"
            "参数:\n- s(可选, 默认 1): 连通所需的最小共享超边数。\n\n"
            "返回: 分量数量、最大分量规模与各分量节点预览。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"s": {"type": "integer", "default": 1}},
            "required": [],
        },
        "category": "structure",
    },
    {
        "name": "get_hyperedge_members",
        "description": (
            "返回指定超边包含的节点列表。\n\n"
            "参数:\n- hyperedge: 超边 id(int) 或名称(str)。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"hyperedge": {"description": "超边 id 或名称"}},
            "required": ["hyperedge"],
        },
        "category": "structure",
    },
    {
        "name": "get_node_hyperedges",
        "description": (
            "返回指定节点所属的超边列表。\n\n参数:\n- node: 节点 id(int) 或名称(str)。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"node": {"description": "节点 id 或名称"}},
            "required": ["node"],
        },
        "category": "structure",
    },
    {
        "name": "find_isolated_nodes",
        "description": "查找不属于任何超边的孤立节点。\n\n返回: 孤立节点数量与预览。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "structure",
    },
    # ── transform ───────────────────────────────────────────────────
    {
        "name": "to_clique_graph",
        "description": (
            "把超图做团展开（clique expansion）得到普通图："
            "两节点之间的边权为共同超边权重之和。\n\n返回: 边数、节点数与边预览。"
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "transform",
    },
    {
        "name": "to_star_graph",
        "description": (
            "把超图做星展开（star expansion）得到节点-超边二部图。\n\n"
            "返回: 二部图节点数（num_nodes + num_hyperedges）与二部边数。"
        ),
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "transform",
    },
    # ── centrality ──────────────────────────────────────────────────
    {
        "name": "compute_centrality",
        "description": (
            "在团展开投影图上计算节点中心性。\n\n"
            "参数:\n"
            "- kind: degree | betweenness | closeness | eigenvector | pagerank。\n"
            "- top_k(可选, 默认 10): 返回的最高分节点数。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["degree", "betweenness", "closeness", "eigenvector", "pagerank"],
                    "default": "degree",
                },
                "top_k": {"type": "integer", "default": 10},
            },
            "required": ["kind"],
        },
        "category": "centrality",
    },
    {
        "name": "compute_hypergraph_pagerank",
        "description": (
            "计算超图原生 PageRank：在节点-超边随机游走上求稳态分布（无需图形投影）。\n\n"
            "参数:\n- damping(可选, 默认 0.85): 阻尼系数。\n- top_k(可选, 默认 10)。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "damping": {"type": "number", "default": 0.85},
                "top_k": {"type": "integer", "default": 10},
            },
            "required": [],
        },
        "category": "centrality",
    },
    # ── community ───────────────────────────────────────────────────
    {
        "name": "detect_communities",
        "description": (
            "在团展开投影图上做社群检测。\n\n"
            "参数:\n"
            "- algorithm: louvain | greedy_modularity | label_propagation。\n\n"
            "返回: 社群数量、模块度与各社群节点预览。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "algorithm": {
                    "type": "string",
                    "enum": ["louvain", "greedy_modularity", "label_propagation"],
                    "default": "louvain",
                }
            },
            "required": [],
        },
        "category": "community",
    },
    # ── path ────────────────────────────────────────────────────────
    {
        "name": "shortest_path",
        "description": (
            "在团展开投影图上求两节点间最短路径。\n\n"
            "参数:\n- source: 起点节点 id 或名称。\n- target: 终点节点 id 或名称。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"description": "起点节点 id 或名称"},
                "target": {"description": "终点节点 id 或名称"},
            },
            "required": ["source", "target"],
        },
        "category": "path",
    },
    {
        "name": "average_shortest_path_length",
        "description": "在团展开投影图的最大连通分量上计算平均最短路径长度。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "path",
    },
    # ── similarity ──────────────────────────────────────────────────
    {
        "name": "hyperedge_similarity",
        "description": (
            "计算两条超边的 Jaccard 相似度（基于成员节点集合）。\n\n"
            "参数:\n- hyperedge_a / hyperedge_b: 超边 id 或名称。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "hyperedge_a": {"description": "超边 id 或名称"},
                "hyperedge_b": {"description": "超边 id 或名称"},
            },
            "required": ["hyperedge_a", "hyperedge_b"],
        },
        "category": "similarity",
    },
    {
        "name": "node_similarity",
        "description": (
            "计算两节点的相似度（基于共享超边集合的 Jaccard）。\n\n"
            "参数:\n- node_a / node_b: 节点 id 或名称。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_a": {"description": "节点 id 或名称"},
                "node_b": {"description": "节点 id 或名称"},
            },
            "required": ["node_a", "node_b"],
        },
        "category": "similarity",
    },
    # ── dataset ─────────────────────────────────────────────────────
    {
        "name": "list_datasets",
        "description": (
            "列出可用的超图数据集（全局共享 + 当前用户私有）。\n\n"
            "参数:\n- scope: global | user | all（默认 all）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["global", "user", "all"], "default": "all"}
            },
            "required": [],
        },
        "category": "dataset",
    },
    {
        "name": "load_dataset",
        "description": (
            "把数据集加载到当前会话并覆盖原有超图。\n\n"
            "参数:\n- dataset_id: 数据集标识。\n- scope: global | user（默认 global）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dataset_id": {"type": "string"},
                "scope": {"type": "string", "enum": ["global", "user"], "default": "global"},
            },
            "required": ["dataset_id"],
        },
        "category": "dataset",
    },
    # ── hypergraph ML ───────────────────────────────────────────────
    {
        "name": "train_hypergraph_model",
        "description": (
            "在当前超图上训练节点分类超图神经网络（异步作业）。\n\n"
            "要求当前超图带有 node_label（可选 node_feat、train/val/test 掩码）。\n"
            "支持模型: hgnn | hgcn | hnhn | unignn。\n\n"
            "参数:\n"
            "- model(可选, 默认 hgnn): 超图卷积模型。\n"
            "- hidden(可选, 默认 16): 隐层维度。\n"
            "- layers(可选, 默认 2): 卷积层数。\n"
            "- dropout / lr / epochs / weight_decay / patience / seed: 训练超参。\n"
            "- model_id(可选): 模型保存名；缺省自动生成。\n"
            "- save(可选, 默认 true): 是否保存模型工件。\n\n"
            "返回: async=true、job_id、status='queued'。训练为长耗时作业："
            "上层 MCP/Agent 会自动轮询到终态并返回指标，请勿重复提交；"
            "直连 HTTP 时可轮询 GET /sessions/{session_id}/jobs/{job_id} 读取结果。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "enum": ["hgnn", "hgcn", "hnhn", "unignn"],
                    "default": "hgnn",
                },
                "hidden": {"type": "integer", "default": 16},
                "layers": {"type": "integer", "default": 2},
                "dropout": {"type": "number", "default": 0.5},
                "lr": {"type": "number", "default": 0.05},
                "epochs": {"type": "integer", "default": 200},
                "weight_decay": {"type": "number", "default": 0.0005},
                "patience": {"type": "integer", "default": 60},
                "seed": {"type": "integer", "default": 42},
                "model_id": {"type": "string"},
                "save": {"type": "boolean", "default": True},
            },
            "required": [],
        },
        "category": "ml",
    },
    {
        "name": "infer_hypergraph_model",
        "description": (
            "用已保存的超图神经网络模型对当前超图做节点分类推理。\n\n"
            "参数:\n- model_id: 已保存模型标识（见 list_models）。\n"
            "- top_k(可选, 默认 20): 高置信度预测预览条数。\n"
            "- include_embeddings(可选, 默认 false): 是否返回节点嵌入预览。\n\n"
            "返回: 预测预览、类别名；若当前超图带标签，同时返回准确率与 macro-F1。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string"},
                "top_k": {"type": "integer", "default": 20},
                "include_embeddings": {"type": "boolean", "default": False},
            },
            "required": ["model_id"],
        },
        "category": "ml",
    },
    {
        "name": "list_models",
        "description": "列出当前用户已保存的超图神经网络模型工件。\n\n返回: 模型元信息列表。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "ml",
    },
    {
        "name": "delete_model",
        "description": "删除指定的模型工件。\n\n参数:\n- model_id: 模型标识。",
        "inputSchema": {
            "type": "object",
            "properties": {"model_id": {"type": "string"}},
            "required": ["model_id"],
        },
        "category": "ml",
    },
    {
        "name": "list_builtin_datasets",
        "description": "列出内置超图数据集（带社区结构与节点标签，用于节点分类演示）。",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "category": "dataset",
    },
]


def get_tools() -> List[dict]:
    return TOOLS


def get_tool(name: str) -> Dict | None:
    for tool in TOOLS:
        if tool["name"] == name:
            return tool
    return None


def tool_names() -> List[str]:
    return [t["name"] for t in TOOLS]


def tools_by_category() -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for tool in TOOLS:
        out.setdefault(tool["category"], []).append(tool)
    return out
