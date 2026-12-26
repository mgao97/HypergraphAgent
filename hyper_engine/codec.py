"""HyperGraphData <-> document/JSON view conversion.

``hypergraph_to_document`` outputs a "complete structure snapshot" for frontend visualization and LLM reading:
nodes (with degree and name) and hyperedges (with members and weight). For large graphs, the caller decides whether to paginate.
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
