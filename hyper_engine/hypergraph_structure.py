"""超图结构计算（纯函数层，只依赖 numpy / scipy）。

本模块不依赖 HyperGraphData，接收原始数组（节点数、超边数、关联矩阵）
并返回可序列化结果，从而避免循环依赖，并让算法层可以被独立测试。

术语约定（与 HypergraphAgent / 超图理论一致）：
- 关联矩阵 H: shape [num_nodes, num_hyperedges]，H[i, e] = 1 表示节点 i 属于超边 e。
- 节点度 d(v): 节点所在的超边数量。
- 超边度 δ(e): 超边包含的节点数量（基数 cardinality）。
- clique expansion（团展开）: A = H W H^T - diag，两点权重为共同超边权重之和。
- star expansion（星展开）: 构造节点-超边二部图。
- s-邻接 / s-连通: 两个节点至少共享 s 条超边才算相邻。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # scipy 是引擎核心依赖，但仍允许在缺省时降级
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def build_incidence(
    num_nodes: int,
    num_hyperedges: int,
    hyperedge_index: np.ndarray,
):
    """由 COO 关联索引构造 CSR 关联矩阵 H [num_nodes, num_hyperedges]。"""
    if sp is None:  # pragma: no cover
        raise RuntimeError("计算关联矩阵需要 scipy，请先安装 scipy。")
    idx = np.asarray(hyperedge_index, dtype=np.int64)
    if idx.size == 0:
        data = np.zeros(0, dtype=np.float32)
        rows = np.zeros(0, dtype=np.int64)
        cols = np.zeros(0, dtype=np.int64)
    else:
        rows = idx[0]
        cols = idx[1]
        data = np.ones(rows.shape[0], dtype=np.float32)
    return sp.csr_matrix(
        (data, (rows, cols)), shape=(int(num_nodes), int(num_hyperedges))
    )


def degrees_from_incidence(H) -> np.ndarray:
    """节点度：每个节点所在的超边数量。"""
    return np.asarray(H.sum(axis=1)).ravel().astype(np.int64)


def cardinalities_from_incidence(H) -> np.ndarray:
    """超边度：每条超边包含的节点数量。"""
    return np.asarray(H.sum(axis=0)).ravel().astype(np.int64)


def clique_expansion(H, weights: Optional[np.ndarray] = None):
    """团展开：返回 (edge_index[2,E], edge_weight[E])，不含自环。

    A = H · diag(w) · H^T；对角线为节点承载的总超边权重，非对角线为共现权重。
    """
    num_nodes = H.shape[0]
    if weights is None:
        W = sp.identity(H.shape[1], format="csr", dtype=np.float32)
    else:
        W = sp.diags(np.asarray(weights, dtype=np.float32), format="csr")
    A = (H @ W @ H.T).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    coo = A.tocoo()
    edge_index = np.vstack([coo.row, coo.col]).astype(np.int64)
    edge_weight = coo.data.astype(np.float32)
    return edge_index, edge_weight


def star_expansion_edge_index(
    num_nodes: int,
    num_hyperedges: int,
    hyperedge_index: np.ndarray,
) -> np.ndarray:
    """星展开：节点-超边二部图的边索引，超边节点编号为 num_nodes + e。"""
    idx = np.asarray(hyperedge_index, dtype=np.int64)
    if idx.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    node_side = idx[0]
    hedge_side = num_nodes + idx[1]
    return np.vstack([node_side, hedge_side]).astype(np.int64)


def _node_hyperedge_sets(H) -> List[set]:
    """每个节点所属超边集合，用于 s-邻接 / s-连通计算。"""
    csr = H.tocsr()
    out: List[set] = []
    indptr, indices = csr.indptr, csr.indices
    for i in range(csr.shape[0]):
        out.append(set(int(x) for x in indices[indptr[i] : indptr[i + 1]]))
    return out


def s_connected_components(H, s: int = 1) -> Tuple[List[int], int]:
    """基于"至少共享 s 条超边"的 s-连通分量（并查集实现）。

    返回 (每个节点的分量标签, 分量数量)。
    """
    s = max(1, int(s))
    num_nodes = H.shape[0]
    node_hedges = _node_hyperedge_sets(H)
    parent = list(range(num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 用 超边 -> 节点 的倒排，只在同一超边内两两比较，避免 O(N^2)
    csc = H.tocsc()
    indptr, indices = csc.indptr, csc.indices
    for e in range(csc.shape[1]):
        members = [int(x) for x in indices[indptr[e] : indptr[e + 1]]]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if len(node_hedges[a] & node_hedges[b]) >= s:
                    union(a, b)

    labels = [find(i) for i in range(num_nodes)]
    remap: Dict[int, int] = {}
    compact = []
    for lab in labels:
        if lab not in remap:
            remap[lab] = len(remap)
        compact.append(remap[lab])
    return compact, len(remap)


def s_adjacency_pairs(H, s: int = 1) -> List[Tuple[int, int]]:
    """返回满足 s-邻接的节点对（去重，i < j）。"""
    s = max(1, int(s))
    node_hedges = _node_hyperedge_sets(H)
    csc = H.tocsc()
    indptr, indices = csc.indptr, csc.indices
    pairs: set = set()
    for e in range(csc.shape[1]):
        members = [int(x) for x in indices[indptr[e] : indptr[e + 1]]]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if len(node_hedges[a] & node_hedges[b]) >= s:
                    pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def to_networkx_clique(H, node_names: Optional[Sequence[str]] = None, weights=None):
    """基于团展开构造 networkx.Graph（普通图投影）。"""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(H.shape[0]))
    edge_index, edge_weight = clique_expansion(H, weights)
    for k in range(edge_index.shape[1]):
        G.add_edge(int(edge_index[0, k]), int(edge_index[1, k]), weight=float(edge_weight[k]))
    if node_names is not None:
        mapping = {i: str(node_names[i]) for i in range(len(node_names))}
        G = nx.relabel_nodes(G, mapping)
    return G


def structural_metadata(H, weights=None) -> Dict[str, object]:
    """超图结构级元信息摘要。"""
    node_deg = degrees_from_incidence(H)
    hedge_deg = cardinalities_from_incidence(H)
    num_nodes = int(H.shape[0])
    num_hyperedges = int(H.shape[1])
    nnz = int(H.nnz)
    return {
        "num_nodes": num_nodes,
        "num_hyperedges": num_hyperedges,
        "num_incidences": nnz,
        "avg_node_degree": float(node_deg.mean()) if num_nodes else 0.0,
        "avg_hyperedge_cardinality": float(hedge_deg.mean()) if num_hyperedges else 0.0,
        "max_node_degree": int(node_deg.max()) if num_nodes else 0,
        "max_hyperedge_cardinality": int(hedge_deg.max()) if num_hyperedges else 0,
        "isolated_nodes": int((node_deg == 0).sum()) if num_nodes else 0,
        "singleton_hyperedges": int((hedge_deg <= 1).sum()) if num_hyperedges else 0,
    }
