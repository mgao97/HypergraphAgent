"""HyperGraphData: general-purpose hypergraph data container (read-only).

The design mirrors iGraph's GraphData, but promotes "edges" to "hyperedges": a plain graph's edge_index
becomes here hyperedge_index, the COO representation of the incidence matrix.

Internal storage conventions
----------------------------
[Basic structure]
    hyperedge_index : np.ndarray, shape [2, nnz], dtype int64
                      hyperedge_index[0] = node id
                      hyperedge_index[1] = hyperedge id
                      i.e. one "incidence"; together the two rows are equivalent to the
                      coordinate list (COO) of the nonzeros of incidence matrix H. H has shape [num_nodes, num_hyperedges].
    hyperedge_ptr   : np.ndarray, shape [num_hyperedges + 1], dtype int64 (optional)
                      CSR-style offsets grouped by hyperedge; derived from hyperedge_index when omitted.

[Optional attributes]
    hyperedge_weight : np.ndarray, shape [M], dtype float32         hyperedge weight
    node_feat        : np.ndarray, shape [N, *], dtype float32       node features
    hyperedge_feat   : np.ndarray, shape [M, *], dtype float32       hyperedge features
    node_text        : List[str], length N                           node text (TAG)
    hyperedge_text   : List[str], length M                           hyperedge text (TAG)
    hypergraph_desc  : str                                           hypergraph text description

[Hypergraph learning]
    node_label       : np.ndarray, shape [N] (int64/object) or [N, C] (float32, one-hot)
    node_type        : np.ndarray, shape [N], dtype object (str type name)
    hyperedge_label  : np.ndarray, shape [M] or [M, C]
    hyperedge_type   : np.ndarray, shape [M], dtype object
    label_names      : List[str]                                     class names
    train_mask / val_mask / test_mask : np.ndarray, shape [N], dtype bool

[Name mappings]
    _id2node  : Dict[int, str]     node_id    -> node_name
    _node2id  : Dict[str, int]     node_name  -> node_id
    _id2hedge : Dict[int, str]     hedge_id   -> hedge_name
    _hedge2id : Dict[str, int]     hedge_name -> hedge_id

Read-only contract
------------------
This object does not support insertion, deletion, or modification. Any "edit" is done by constructing a new HyperGraphData,
so downstream algorithms and GNNs always receive a consistent snapshot.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from hyper_engine import hypergraph_structure as _hs


class HyperGraphData:
    """General-purpose hypergraph data container (read-only)."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        num_nodes: int = 0,
        num_hyperedges: Optional[int] = None,
        hyperedge_index: Optional[np.ndarray] = None,
        *,
        hyperedge_ptr: Optional[np.ndarray] = None,
        # Name mappings
        id2node: Optional[Dict[int, str]] = None,
        node2id: Optional[Dict[str, int]] = None,
        id2hedge: Optional[Dict[int, str]] = None,
        hedge2id: Optional[Dict[str, int]] = None,
        # Structural attributes
        hyperedge_weight: Optional[np.ndarray] = None,
        node_feat: Optional[np.ndarray] = None,
        hyperedge_feat: Optional[np.ndarray] = None,
        # Text
        node_text: Optional[List[str]] = None,
        hyperedge_text: Optional[List[str]] = None,
        hypergraph_desc: Optional[str] = None,
        # Hypergraph learning
        node_label: Optional[Union[List, np.ndarray]] = None,
        node_type: Optional[Union[List[str], np.ndarray]] = None,
        hyperedge_label: Optional[Union[List, np.ndarray]] = None,
        hyperedge_type: Optional[Union[List[str], np.ndarray]] = None,
        label_names: Optional[List[str]] = None,
        train_mask: Optional[np.ndarray] = None,
        val_mask: Optional[np.ndarray] = None,
        test_mask: Optional[np.ndarray] = None,
        # Metadata
        name: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        transform_log: Optional[List[str]] = None,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.name = str(name)
        self.hypergraph_desc = hypergraph_desc
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.transform_log: List[str] = list(transform_log or [])

        # ── Incidence structure ─────────────────────────────────────
        if hyperedge_index is None:
            idx = np.empty((2, 0), dtype=np.int64)
        else:
            idx = np.asarray(hyperedge_index, dtype=np.int64)
            if idx.ndim != 2 or idx.shape[0] != 2:
                raise ValueError(
                    "hyperedge_index 必须是 shape [2, nnz] 的二维数组，"
                    f"实际 shape={idx.shape}"
                )
            idx = np.ascontiguousarray(idx, dtype=np.int64)

        if num_hyperedges is None:
            num_hyperedges = int(idx[1].max()) + 1 if idx.size else 0
        self.num_hyperedges = int(num_hyperedges)

        self._validate_incidence(idx)
        self.hyperedge_index = idx

        # ── Name mappings ───────────────────────────────────────────
        self._id2node, self._node2id = self._resolve_map(id2node, node2id)
        self._id2hedge, self._hedge2id = self._resolve_map(
            id2hedge, hedge2id, id_name="hyperedge"
        )

        # ── Structural attributes ───────────────────────────────────
        self.hyperedge_weight = self._as_float_1d(hyperedge_weight, "hyperedge_weight")
        self.node_feat = self._as_float_feat(node_feat, self.num_nodes, "node_feat")
        self.hyperedge_feat = self._as_float_feat(
            hyperedge_feat, self.num_hyperedges, "hyperedge_feat"
        )
        if self.hyperedge_weight is not None:
            self._check_len(self.hyperedge_weight, self.num_hyperedges, "hyperedge_weight")

        # ── Text ────────────────────────────────────────────────────
        self.node_text = self._as_str_list(node_text, self.num_nodes, "node_text")
        self.hyperedge_text = self._as_str_list(
            hyperedge_text, self.num_hyperedges, "hyperedge_text"
        )

        # ── Hypergraph learning ─────────────────────────────────────
        self.node_label = self._as_label(node_label, self.num_nodes, "node_label")
        self.node_type = self._as_type(node_type, self.num_nodes, "node_type")
        self.hyperedge_label = self._as_label(
            hyperedge_label, self.num_hyperedges, "hyperedge_label"
        )
        self.hyperedge_type = self._as_type(
            hyperedge_type, self.num_hyperedges, "hyperedge_type"
        )
        self.label_names = list(label_names) if label_names is not None else None
        self.train_mask = self._as_mask(train_mask, self.num_nodes, "train_mask")
        self.val_mask = self._as_mask(val_mask, self.num_nodes, "val_mask")
        self.test_mask = self._as_mask(test_mask, self.num_nodes, "test_mask")

        # ── Derived structural info (lazy-loaded) ────────────────────
        self._hyperedge_ptr: Optional[np.ndarray] = (
            np.asarray(hyperedge_ptr, dtype=np.int64) if hyperedge_ptr is not None else None
        )
        self._incidence_cache = None

    # ------------------------------------------------------------------
    # Validation / normalization helpers
    # ------------------------------------------------------------------

    def _validate_incidence(self, idx: np.ndarray) -> None:
        if idx.size == 0:
            return
        if int(idx.min()) < 0:
            raise ValueError("hyperedge_index 含负 id")
        if self.num_nodes and int(idx[0].max()) >= self.num_nodes:
            raise ValueError(
                f"节点 id 越界：max={int(idx[0].max())} >= num_nodes={self.num_nodes}"
            )
        if self.num_hyperedges and int(idx[1].max()) >= self.num_hyperedges:
            raise ValueError(
                f"超边 id 越界：max={int(idx[1].max())} >= num_hyperedges={self.num_hyperedges}"
            )
        if self.num_nodes == 0 and idx[0].size:
            self.num_nodes = int(idx[0].max()) + 1

    @staticmethod
    def _resolve_map(
        forward: Optional[Dict[int, str]],
        reverse: Optional[Dict[str, int]],
        id_name: str = "node",
    ) -> Tuple[Dict[int, str], Dict[str, int]]:
        if forward and not reverse:
            reverse = {v: k for k, v in forward.items()}
        elif reverse and not forward:
            forward = {v: k for k, v in reverse.items()}
        elif forward and reverse:
            if len(forward) != len(reverse):
                raise ValueError(f"{id_name} 的 id2name 与 name2id 长度不一致")
        return dict(forward or {}), dict(reverse or {})

    @staticmethod
    def _as_float_1d(value, name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        return arr

    @staticmethod
    def _as_float_feat(value, expected: int, name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if expected and arr.shape[0] != expected:
            raise ValueError(
                f"{name} 第一维({arr.shape[0]})与数量({expected})不一致"
            )
        return arr

    @staticmethod
    def _as_str_list(value, expected: int, name: str) -> Optional[List[str]]:
        if value is None:
            return None
        lst = [str(x) for x in value]
        if expected and len(lst) != expected:
            raise ValueError(f"{name} 长度({len(lst)})与数量({expected})不一致")
        return lst

    @staticmethod
    def _as_label(value, expected: int, name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value)
        if expected and arr.shape[0] != expected:
            raise ValueError(f"{name} 第一维({arr.shape[0]})与数量({expected})不一致")
        if arr.ndim == 2:
            return arr.astype(np.float32)
        if arr.dtype.kind in ("U", "S", "O"):
            return arr.astype(object)
        if arr.dtype.kind in ("i", "u"):
            return arr.astype(np.int64)
        return arr.astype(np.float32)

    @staticmethod
    def _as_type(value, expected: int, name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value).reshape(-1)
        if expected and arr.shape[0] != expected:
            raise ValueError(f"{name} 长度({arr.shape[0]})与数量({expected})不一致")
        return arr.astype(object)

    @staticmethod
    def _as_mask(value, expected: int, name: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        arr = np.asarray(value, dtype=bool).reshape(-1)
        if expected and arr.shape[0] != expected:
            raise ValueError(f"{name} 长度({arr.shape[0]})与 num_nodes({expected})不一致")
        return arr

    @staticmethod
    def _check_len(arr: np.ndarray, expected: int, name: str) -> None:
        if expected and len(arr) != expected:
            raise ValueError(f"{name} 长度({len(arr)})与数量({expected})不一致")

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def num_incidences(self) -> int:
        """Total number of incidences = number of nonzero entries in the incidence matrix = sum_e |e|."""
        return int(self.hyperedge_index.shape[1])

    @property
    def is_weighted(self) -> bool:
        return self.hyperedge_weight is not None

    @property
    def density(self) -> float:
        """Density of the incidence matrix."""
        denom = self.num_nodes * self.num_hyperedges
        return float(self.num_incidences / denom) if denom else 0.0

    # ------------------------------------------------------------------
    # Incidence matrix and structural computations
    # ------------------------------------------------------------------

    def incidence_matrix(self):
        """Return the CSR incidence matrix H [num_nodes, num_hyperedges]."""
        if self._incidence_cache is None:
            self._incidence_cache = _hs.build_incidence(
                self.num_nodes, self.num_hyperedges, self.hyperedge_index
            )
        return self._incidence_cache

    def node_degrees(self) -> np.ndarray:
        """Node degree d(v): the number of hyperedges containing each node."""
        return _hs.degrees_from_incidence(self.incidence_matrix())

    def hyperedge_cardinalities(self) -> np.ndarray:
        """Hyperedge cardinality δ(e): the number of nodes contained in each hyperedge."""
        return _hs.cardinalities_from_incidence(self.incidence_matrix())

    def hyperedges_of_node(self, node_id: int) -> List[int]:
        """List of ids of the hyperedges containing the node."""
        H = self.incidence_matrix()
        return [int(e) for e in H.indices[H.indptr[node_id] : H.indptr[node_id + 1]]]

    def nodes_of_hyperedge(self, hedge_id: int) -> List[int]:
        """List of ids of the nodes contained in the hyperedge."""
        H = self.incidence_matrix().tocsc()
        return [int(v) for v in H.indices[H.indptr[hedge_id] : H.indptr[hedge_id + 1]]]

    def is_isolated_node(self, node_id: int) -> bool:
        """Isolated nodes: not contained in any hyperedge."""
        return len(self.hyperedges_of_node(node_id)) == 0

    def structural_metadata(self) -> Dict[str, object]:
        """Structural metadata summary."""
        return _hs.structural_metadata(self.incidence_matrix(), self.hyperedge_weight)

    def s_connected_components(self, s: int = 1) -> Tuple[List[int], int]:
        """Connected components based on s-connectivity."""
        return _hs.s_connected_components(self.incidence_matrix(), s)

    def s_adjacency_pairs(self, s: int = 1) -> List[Tuple[int, int]]:
        """s-adjacent node pairs."""
        return _hs.s_adjacency_pairs(self.incidence_matrix(), s)

    # ------------------------------------------------------------------
    # Expansion / projection
    # ------------------------------------------------------------------

    def to_clique(self) -> Tuple[np.ndarray, np.ndarray]:
        """Clique expansion: return a plain-graph representation as (edge_index[2,E], edge_weight[E])."""
        return _hs.clique_expansion(self.incidence_matrix(), self.hyperedge_weight)

    def to_star(self) -> np.ndarray:
        """Star expansion: return edge_index[2, nnz] of the node-hyperedge bipartite graph.

        Hyperedge nodes are numbered num_nodes + e.
        """
        return _hs.star_expansion_edge_index(
            self.num_nodes, self.num_hyperedges, self.hyperedge_index
        )

    def to_networkx(self, use_names: bool = False):
        """Export a networkx.Graph based on clique expansion."""
        names = None
        if use_names and self._id2node:
            names = [self._id2node.get(i, str(i)) for i in range(self.num_nodes)]
        return _hs.to_networkx_clique(
            self.incidence_matrix(), node_names=names, weights=self.hyperedge_weight
        )

    # ------------------------------------------------------------------
    # Name mappings
    # ------------------------------------------------------------------

    def node_name(self, node_id: int) -> str:
        return self._id2node.get(int(node_id), str(node_id))

    def node_id(self, node_name: str) -> Optional[int]:
        return self._node2id.get(str(node_name))

    def hyperedge_name(self, hedge_id: int) -> str:
        return self._id2hedge.get(int(hedge_id), str(hedge_id))

    def hyperedge_id(self, hedge_name: str) -> Optional[int]:
        return self._hedge2id.get(str(hedge_name))

    # Names compatible with iGraph GraphData
    @property
    def id2node(self) -> Dict[int, str]:
        return self._id2node

    @property
    def node2id(self) -> Dict[str, int]:
        return self._node2id

    @property
    def id2hedge(self) -> Dict[int, str]:
        return self._id2hedge

    @property
    def hedge2id(self) -> Dict[str, int]:
        return self._hedge2id

    def __repr__(self) -> str:  # pragma: no cover - for debugging
        return (
            f"HyperGraphData(name={self.name!r}, num_nodes={self.num_nodes}, "
            f"num_hyperedges={self.num_hyperedges}, num_incidences={self.num_incidences})"
        )
