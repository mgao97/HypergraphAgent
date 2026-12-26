"""Hypergraph structure computations (pure-function layer, depends only on numpy / scipy).

This module does not depend on HyperGraphData; it takes raw arrays (node count, hyperedge count, incidence matrix)
and returns serializable results, avoiding circular dependencies and allowing the algorithm layer to be tested independently.

Terminology conventions (consistent with HypergraphAgent / hypergraph theory):
- Incidence matrix H: shape [num_nodes, num_hyperedges]; H[i, e] = 1 means node i belongs to hyperedge e.
- Node degree d(v): the number of hyperedges containing the node.
- Hyperedge cardinality δ(e): the number of nodes contained in the hyperedge.
- clique expansion: A = H W H^T - diag; the weight between two nodes is the sum of weights of their shared hyperedges.
- star expansion: constructs the node-hyperedge bipartite graph.
- s-adjacency / s-connectivity: two nodes are adjacent only if they share at least s hyperedges.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # scipy is a core engine dependency, but still allow degradation when it is unavailable
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None  # type: ignore


def build_incidence(
    num_nodes: int,
    num_hyperedges: int,
    hyperedge_index: np.ndarray,
):
    """Build the CSR incidence matrix H [num_nodes, num_hyperedges] from COO incidence indices."""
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
    """Node degrees: the number of hyperedges containing each node."""
    return np.asarray(H.sum(axis=1)).ravel().astype(np.int64)


def cardinalities_from_incidence(H) -> np.ndarray:
    """Hyperedge cardinalities: the number of nodes contained in each hyperedge."""
    return np.asarray(H.sum(axis=0)).ravel().astype(np.int64)


def clique_expansion(H, weights: Optional[np.ndarray] = None):
    """Clique expansion: return (edge_index[2,E], edge_weight[E]) without self-loops.

    A = H · diag(w) · H^T; the diagonal holds the total hyperedge weight carried by each node, and off-diagonal entries hold co-occurrence weights.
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
    """Star expansion: edge indices of the node-hyperedge bipartite graph; hyperedge nodes are numbered num_nodes + e."""
    idx = np.asarray(hyperedge_index, dtype=np.int64)
    if idx.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    node_side = idx[0]
    hedge_side = num_nodes + idx[1]
    return np.vstack([node_side, hedge_side]).astype(np.int64)


def _node_hyperedge_sets(H) -> List[set]:
    """Set of hyperedges containing each node, used for s-adjacency / s-connectivity computations."""
    csr = H.tocsr()
    out: List[set] = []
    indptr, indices = csr.indptr, csr.indices
    for i in range(csr.shape[0]):
        out.append(set(int(x) for x in indices[indptr[i] : indptr[i + 1]]))
    return out


def s_connected_components(H, s: int = 1) -> Tuple[List[int], int]:
    """s-connected components based on "sharing at least s hyperedges" (union-find implementation).

    Return (component label for each node, number of components).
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

    # Use the hyperedge -> node inverted index and compare pairs only within the same hyperedge to avoid O(N^2)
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
    """Return node pairs satisfying s-adjacency (deduplicated, i < j)."""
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
    """Build a networkx.Graph from clique expansion (plain-graph projection)."""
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
    """Structural metadata summary of the hypergraph."""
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
