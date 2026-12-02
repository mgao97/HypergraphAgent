"""HyperGraphData <-> 文档/JSON 视图转换。

``hypergraph_to_document`` 输出面向前端可视化与 LLM 阅读的"完整结构快照"：
节点（含度与名称）与超边（含成员与权重）。规模较大时由调用方决定是否分页。
"""

from __future__ import annotations

from typing import Any, Dict

from hyper_engine.hypergraph_data import HyperGraphData


def hypergraph_to_document(hg: HyperGraphData) -> Dict[str, Any]:
    deg = hg.node_degrees()
    card = hg.hyperedge_cardinalities()

    nodes = [
        {"id": int(i), "name": hg.node_name(int(i)), "degree": int(deg[i])}
        for i in range(hg.num_nodes)
    ]
    hyperedges = []
    for e in range(hg.num_hyperedges):
        members = hg.nodes_of_hyperedge(e)
        hyperedges.append(
            {
                "id": e,
                "name": hg.hyperedge_name(e),
                "cardinality": int(card[e]),
                "members": members,
                "weight": float(hg.hyperedge_weight[e]) if hg.hyperedge_weight is not None else None,
            }
        )

    return {
        "name": hg.name,
        "num_nodes": hg.num_nodes,
        "num_hyperedges": hg.num_hyperedges,
        "num_incidences": hg.num_incidences,
        "weighted": hg.is_weighted,
        "nodes": nodes,
        "hyperedges": hyperedges,
        "metadata": hg.metadata,
    }
