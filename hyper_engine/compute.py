"""Classic hypergraph algorithm computation layer.

Responsibility: run hypergraph structure and graph-theoretic analysis on HyperGraphData, returning JSON-serializable
result dictionaries. All methods keep "pure computation" semantics: they do not read or write sessions and do not mutate input objects;
session-level writes (load/clear/subgraph replacement) are handled by the upper dispatch layer.

Scale convention: any node/hyperedge list returns at most 20 items by default; fine-grained enumerations are previews only.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hyper_engine import hypergraph_structure as _hs
from hyper_engine.hypergraph_data import HyperGraphData

_MAX_LIST_ITEMS = 20


def _truncate(lst: list, limit: int = _MAX_LIST_ITEMS) -> Tuple[list, bool]:
    if len(lst) > limit:
        return lst[:limit], True
    return lst, False


def _stats(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {"mean": 0.0, "max": 0, "min": 0, "median": 0.0, "std": 0.0}
    vals = [float(v) for v in values]
    return {
        "mean": round(statistics.mean(vals), 4),
        "max": int(max(vals)),
        "min": int(min(vals)),
        "median": round(statistics.median(vals), 4),
        "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
    }


def _resolve_node(hg: HyperGraphData, ref: Any) -> Optional[int]:
    """A node reference can be an id (int) or a name (str)."""
    if isinstance(ref, (int, np.integer)) and not isinstance(ref, bool):
        nid = int(ref)
        return nid if 0 <= nid < hg.num_nodes else None
    if isinstance(ref, str):
        if ref.isdigit():
            nid = int(ref)
            if 0 <= nid < hg.num_nodes:
                return nid
        return hg.node_id(ref)
    return None


def _resolve_hyperedge(hg: HyperGraphData, ref: Any) -> Optional[int]:
    if isinstance(ref, (int, np.integer)) and not isinstance(ref, bool):
        eid = int(ref)
        return eid if 0 <= eid < hg.num_hyperedges else None
    if isinstance(ref, str):
        if ref.isdigit():
            eid = int(ref)
            if 0 <= eid < hg.num_hyperedges:
                return eid
        return hg.hyperedge_id(ref)
    return None


class HyperCompute:
    """Hypergraph computation toolset. Each method corresponds to one public tool with signature (hg, args) -> dict."""

    # ── Overview ────────────────────────────────────────────────────

    @staticmethod
    def get_hypergraph_info(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图，请先 load_hypergraph"}
        meta = hg.structural_metadata()
        return {
            "success": True,
            "name": hg.name,
            "num_nodes": hg.num_nodes,
            "num_hyperedges": hg.num_hyperedges,
            "num_incidences": hg.num_incidences,
            "density": round(hg.density, 6),
            "weighted": hg.is_weighted,
            "has_node_feat": hg.node_feat is not None,
            "has_node_label": hg.node_label is not None,
            "node_degree_stats": _stats(hg.node_degrees()),
            "hyperedge_cardinality_stats": _stats(hg.hyperedge_cardinalities()),
            "structure": meta,
        }

    # ── Degree distribution ─────────────────────────────────────────

    @staticmethod
    def compute_node_degrees(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        top_k = int(args.get("top_k", 10))
        deg = hg.node_degrees()
        order = np.argsort(-deg)
        top = [
            {"node_id": int(i), "node_name": hg.node_name(int(i)), "degree": int(deg[i])}
            for i in order[:top_k]
        ]
        listed, truncated = _truncate(top)
        return {"success": True, "stats": _stats(deg), "top_nodes": listed, "truncated": truncated}

    @staticmethod
    def compute_hyperedge_cardinalities(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        top_k = int(args.get("top_k", 10))
        card = hg.hyperedge_cardinalities()
        order = np.argsort(-card)
        top = [
            {"hyperedge_id": int(e), "hyperedge_name": hg.hyperedge_name(int(e)), "cardinality": int(card[e])}
            for e in order[:top_k]
        ]
        listed, truncated = _truncate(top)
        return {"success": True, "stats": _stats(card), "top_hyperedges": listed, "truncated": truncated}

    # ── Connectivity / adjacency ────────────────────────────────────

    @staticmethod
    def find_s_connected_components(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        s = int(args.get("s", 1))
        labels, num = hg.s_connected_components(s)
        buckets: Dict[int, List[int]] = {}
        for node, lab in enumerate(labels):
            buckets.setdefault(lab, []).append(node)
        ordered = sorted(buckets.values(), key=len, reverse=True)
        preview = []
        for comp in ordered[:_MAX_LIST_ITEMS]:
            names = [hg.node_name(v) for v in comp[:10]]
            preview.append({"size": len(comp), "nodes_preview": names})
        return {
            "success": True,
            "s": s,
            "num_components": num,
            "largest_size": len(ordered[0]) if ordered else 0,
            "components_preview": preview,
            "truncated": len(ordered) > _MAX_LIST_ITEMS,
        }

    @staticmethod
    def get_hyperedge_members(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        eid = _resolve_hyperedge(hg, args.get("hyperedge"))
        if eid is None:
            return {"success": False, "error": f"无法解析超边: {args.get('hyperedge')!r}"}
        members = hg.nodes_of_hyperedge(eid)
        names = [hg.node_name(v) for v in members]
        listed, truncated = _truncate(names)
        return {
            "success": True,
            "hyperedge_id": eid,
            "hyperedge_name": hg.hyperedge_name(eid),
            "cardinality": len(members),
            "members": listed,
            "truncated": truncated,
        }

    @staticmethod
    def get_node_hyperedges(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        nid = _resolve_node(hg, args.get("node"))
        if nid is None:
            return {"success": False, "error": f"无法解析节点: {args.get('node')!r}"}
        hedges = hg.hyperedges_of_node(nid)
        names = [hg.hyperedge_name(e) for e in hedges]
        listed, truncated = _truncate(names)
        return {
            "success": True,
            "node_id": nid,
            "node_name": hg.node_name(nid),
            "degree": len(hedges),
            "hyperedges": listed,
            "truncated": truncated,
        }

    @staticmethod
    def find_isolated_nodes(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        deg = hg.node_degrees()
        isolated = [int(i) for i in np.where(deg == 0)[0]]
        names = [hg.node_name(i) for i in isolated]
        listed, truncated = _truncate(names)
        return {"success": True, "count": len(isolated), "nodes": listed, "truncated": truncated}

    # ── Expansion / projection ──────────────────────────────────────

    @staticmethod
    def to_clique_graph(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        edge_index, edge_weight = hg.to_clique()
        num_edges = int(edge_index.shape[1])
        preview = [
            {
                "source": hg.node_name(int(edge_index[0, k])),
                "target": hg.node_name(int(edge_index[1, k])),
                "weight": round(float(edge_weight[k]), 4),
            }
            for k in range(min(num_edges, _MAX_LIST_ITEMS))
        ]
        return {
            "success": True,
            "num_edges": num_edges,
            "num_nodes": hg.num_nodes,
            "edges_preview": preview,
            "truncated": num_edges > _MAX_LIST_ITEMS,
        }

    @staticmethod
    def to_star_graph(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        star = hg.to_star()
        return {
            "success": True,
            "num_bipartite_nodes": hg.num_nodes + hg.num_hyperedges,
            "num_bipartite_edges": int(star.shape[1]),
            "note": "超边节点编号从 num_nodes 开始（num_nodes + e）",
        }

    # ── Centrality ──────────────────────────────────────────────────

    @staticmethod
    def compute_centrality(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        import networkx as nx

        kind = str(args.get("kind", "degree")).lower()
        top_k = int(args.get("top_k", 10))
        G = hg.to_networkx()
        try:
            if kind == "degree":
                scores = dict(G.degree(weight="weight"))
            elif kind == "betweenness":
                scores = nx.betweenness_centrality(G, weight="weight")
            elif kind == "closeness":
                scores = nx.closeness_centrality(G)
            elif kind == "eigenvector":
                scores = nx.eigenvector_centrality_numpy(G, weight="weight")
            elif kind == "pagerank":
                scores = nx.pagerank(G, weight="weight")
            else:
                return {"success": False, "error": f"未知的中心性类型: {kind}"}
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": f"{kind} 计算失败: {exc}"}

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top = [
            {"node_id": int(i), "node_name": hg.node_name(int(i)), "score": round(float(s), 6)}
            for i, s in ranked[:top_k]
        ]
        listed, truncated = _truncate(top)
        return {"success": True, "kind": kind, "top_nodes": listed, "truncated": truncated}

    @staticmethod
    def compute_hypergraph_pagerank(hg: Optional[HyperGraphData], args: dict) -> dict:
        """Hypergraph PageRank via node-hyperedge random walks (the normalized version of Zhou et al.)."""
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        damping = float(args.get("damping", 0.85))
        top_k = int(args.get("top_k", 10))
        n = hg.num_nodes
        if n == 0:
            return {"success": False, "error": "超图没有节点"}

        H = hg.incidence_matrix().astype(np.float64)
        w = (
            hg.hyperedge_weight.astype(np.float64)
            if hg.hyperedge_weight is not None
            else np.ones(hg.num_hyperedges, dtype=np.float64)
        )
        dv = np.asarray(H @ w).ravel()
        de = np.asarray(H.sum(axis=0)).ravel()
        inv_dv = np.where(dv > 0, 1.0 / np.maximum(dv, 1e-12), 0.0)
        inv_de = np.where(de > 0, 1.0 / np.maximum(de, 1e-12), 0.0)

        # P = Dv^-1 H W De^-1 H^T
        Dv = np.diag(inv_dv)
        De = np.diag(inv_de)
        W = np.diag(w)
        P = Dv @ H @ W @ De @ H.T
        P = np.asarray(P)

        p = np.full(n, 1.0 / n)
        for _ in range(100):
            new = (1.0 - damping) / n + damping * (P.T @ p)
            if np.abs(new - p).sum() < 1e-10:
                p = new
                break
            p = new

        order = np.argsort(-p)
        top = [
            {"node_id": int(i), "node_name": hg.node_name(int(i)), "score": round(float(p[i]), 6)}
            for i in order[:top_k]
        ]
        listed, truncated = _truncate(top)
        return {"success": True, "damping": damping, "top_nodes": listed, "truncated": truncated}

    # ── Community detection ─────────────────────────────────────────

    @staticmethod
    def detect_communities(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        import networkx as nx

        algo = str(args.get("algorithm", "louvain")).lower()
        G = hg.to_networkx()
        if G.number_of_edges() == 0:
            return {"success": False, "error": "团展开后没有边，无法进行社群检测"}
        try:
            if algo == "louvain":
                communities = nx.community.louvain_communities(G, seed=42)
            elif algo == "greedy_modularity":
                communities = nx.community.greedy_modularity_communities(G)
            elif algo == "label_propagation":
                communities = list(nx.community.label_propagation_communities(G))
            else:
                return {"success": False, "error": f"未知的社群算法: {algo}"}
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": f"{algo} 计算失败: {exc}"}

        ordered = sorted([list(c) for c in communities], key=len, reverse=True)
        preview = [
            {"size": len(c), "nodes_preview": [hg.node_name(int(v)) for v in c[:10]]}
            for c in ordered[:_MAX_LIST_ITEMS]
        ]
        try:
            modularity = round(float(nx.community.modularity(G, communities)), 6)
        except Exception:  # noqa: BLE001
            modularity = None
        return {
            "success": True,
            "algorithm": algo,
            "num_communities": len(ordered),
            "modularity": modularity,
            "communities_preview": preview,
            "truncated": len(ordered) > _MAX_LIST_ITEMS,
        }

    # ── Paths ───────────────────────────────────────────────────────

    @staticmethod
    def shortest_path(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        import networkx as nx

        src = _resolve_node(hg, args.get("source"))
        dst = _resolve_node(hg, args.get("target"))
        if src is None or dst is None:
            return {"success": False, "error": "无法解析 source/target 节点"}
        G = hg.to_networkx()
        try:
            path = nx.shortest_path(G, src, dst)
        except nx.NetworkXNoPath:
            return {"success": True, "reachable": False, "path": []}
        except nx.NodeNotFound as exc:
            return {"success": False, "error": str(exc)}
        return {
            "success": True,
            "reachable": True,
            "length": len(path) - 1,
            "path": [hg.node_name(int(v)) for v in path],
        }

    @staticmethod
    def average_shortest_path_length(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        import networkx as nx

        G = hg.to_networkx()
        if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
            return {"success": False, "error": "团展开后图为空"}
        largest = max(nx.connected_components(G), key=len)
        sub = G.subgraph(largest)
        try:
            value = nx.average_shortest_path_length(sub)
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": str(exc)}
        return {
            "success": True,
            "average_shortest_path_length": round(float(value), 6),
            "largest_component_size": len(largest),
        }

    # ── Similarity ──────────────────────────────────────────────────

    @staticmethod
    def hyperedge_similarity(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        a = _resolve_hyperedge(hg, args.get("hyperedge_a"))
        b = _resolve_hyperedge(hg, args.get("hyperedge_b"))
        if a is None or b is None:
            return {"success": False, "error": "无法解析 hyperedge_a / hyperedge_b"}
        sa = set(hg.nodes_of_hyperedge(a))
        sb = set(hg.nodes_of_hyperedge(b))
        inter, union = sa & sb, sa | sb
        jaccard = len(inter) / len(union) if union else 0.0
        return {
            "success": True,
            "hyperedge_a": hg.hyperedge_name(a),
            "hyperedge_b": hg.hyperedge_name(b),
            "shared_nodes": len(inter),
            "jaccard": round(jaccard, 6),
        }

    @staticmethod
    def node_similarity(hg: Optional[HyperGraphData], args: dict) -> dict:
        if hg is None:
            return {"success": False, "error": "当前会话没有超图"}
        a = _resolve_node(hg, args.get("node_a"))
        b = _resolve_node(hg, args.get("node_b"))
        if a is None or b is None:
            return {"success": False, "error": "无法解析 node_a / node_b"}
        sa = set(hg.hyperedges_of_node(a))
        sb = set(hg.hyperedges_of_node(b))
        inter, union = sa & sb, sa | sb
        jaccard = len(inter) / len(union) if union else 0.0
        return {
            "success": True,
            "node_a": hg.node_name(a),
            "node_b": hg.node_name(b),
            "shared_hyperedges": len(inter),
            "jaccard": round(jaccard, 6),
            "s_adjacent": len(inter) >= 1,
        }


# Mapping from tool name -> computation method (used by dispatch).
TOOL_METHODS = {
    "get_hypergraph_info": HyperCompute.get_hypergraph_info,
    "compute_node_degrees": HyperCompute.compute_node_degrees,
    "compute_hyperedge_cardinalities": HyperCompute.compute_hyperedge_cardinalities,
    "find_s_connected_components": HyperCompute.find_s_connected_components,
    "get_hyperedge_members": HyperCompute.get_hyperedge_members,
    "get_node_hyperedges": HyperCompute.get_node_hyperedges,
    "find_isolated_nodes": HyperCompute.find_isolated_nodes,
    "to_clique_graph": HyperCompute.to_clique_graph,
    "to_star_graph": HyperCompute.to_star_graph,
    "compute_centrality": HyperCompute.compute_centrality,
    "compute_hypergraph_pagerank": HyperCompute.compute_hypergraph_pagerank,
    "detect_communities": HyperCompute.detect_communities,
    "shortest_path": HyperCompute.shortest_path,
    "average_shortest_path_length": HyperCompute.average_shortest_path_length,
    "hyperedge_similarity": HyperCompute.hyperedge_similarity,
    "node_similarity": HyperCompute.node_similarity,
}
