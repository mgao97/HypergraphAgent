"""HyperGraphData: 通用超图数据容器（只读）。

设计对齐 iGraph 的 GraphData，但把"边"提升为"超边"：普通图的 edge_index
在这里变成关联矩阵的 COO 表示 hyperedge_index。

内部存储约定
------------
[基础结构]
    hyperedge_index : np.ndarray, shape [2, nnz], dtype int64
                      hyperedge_index[0] = 节点 id
                      hyperedge_index[1] = 超边 id
                      即一条"关联"(incidence)，两行合起来等价于关联矩阵 H 的
                      非零元坐标列表（COO）。H 的形状为 [num_nodes, num_hyperedges]。
    hyperedge_ptr   : np.ndarray, shape [num_hyperedges + 1], dtype int64（可选）
                      按超边分组的 CSR 式偏移；缺省时由 hyperedge_index 推导。

[可选属性]
    hyperedge_weight : np.ndarray, shape [M], dtype float32         超边权重
    node_feat        : np.ndarray, shape [N, *], dtype float32       节点特征
    hyperedge_feat   : np.ndarray, shape [M, *], dtype float32       超边特征
    node_text        : List[str], 长度 N                             节点文本 (TAG)
    hyperedge_text   : List[str], 长度 M                             超边文本 (TAG)
    hypergraph_desc  : str                                           超图文本描述

[超图学习]
    node_label       : np.ndarray, shape [N] (int64/object) 或 [N, C] (float32, one-hot)
    node_type        : np.ndarray, shape [N], dtype object (str 类型名)
    hyperedge_label  : np.ndarray, shape [M] 或 [M, C]
    hyperedge_type   : np.ndarray, shape [M], dtype object
    label_names      : List[str]                                     类别名
    train_mask / val_mask / test_mask : np.ndarray, shape [N], dtype bool

[名称映射]
    _id2node  : Dict[int, str]     node_id    -> node_name
    _node2id  : Dict[str, int]     node_name  -> node_id
    _id2hedge : Dict[int, str]     hedge_id   -> hedge_name
    _hedge2id : Dict[str, int]     hedge_name -> hedge_id

只读约定
--------
本对象不支持增删改。任何"编辑"都通过构造新的 HyperGraphData 完成，
从而保证下游算法与 GNN 拿到的始终是一致的快照。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from hyper_engine import hypergraph_structure as _hs


class HyperGraphData:
    """通用超图数据容器（只读）。"""

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------

    def __init__(
        self,
        num_nodes: int = 0,
        num_hyperedges: Optional[int] = None,
        hyperedge_index: Optional[np.ndarray] = None,
        *,
        hyperedge_ptr: Optional[np.ndarray] = None,
        # 名称映射
        id2node: Optional[Dict[int, str]] = None,
        node2id: Optional[Dict[str, int]] = None,
        id2hedge: Optional[Dict[int, str]] = None,
        hedge2id: Optional[Dict[str, int]] = None,
        # 结构属性
        hyperedge_weight: Optional[np.ndarray] = None,
        node_feat: Optional[np.ndarray] = None,
        hyperedge_feat: Optional[np.ndarray] = None,
        # 文本
        node_text: Optional[List[str]] = None,
        hyperedge_text: Optional[List[str]] = None,
        hypergraph_desc: Optional[str] = None,
        # 超图学习
        node_label: Optional[Union[List, np.ndarray]] = None,
        node_type: Optional[Union[List[str], np.ndarray]] = None,
        hyperedge_label: Optional[Union[List, np.ndarray]] = None,
        hyperedge_type: Optional[Union[List[str], np.ndarray]] = None,
        label_names: Optional[List[str]] = None,
        train_mask: Optional[np.ndarray] = None,
        val_mask: Optional[np.ndarray] = None,
        test_mask: Optional[np.ndarray] = None,
        # 元信息
        name: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        transform_log: Optional[List[str]] = None,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.name = str(name)
        self.hypergraph_desc = hypergraph_desc
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.transform_log: List[str] = list(transform_log or [])

        # ── 关联结构 ────────────────────────────────────────────────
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

        # ── 名称映射 ────────────────────────────────────────────────
        self._id2node, self._node2id = self._resolve_map(id2node, node2id)
        self._id2hedge, self._hedge2id = self._resolve_map(
            id2hedge, hedge2id, id_name="hyperedge"
        )

        # ── 结构属性 ────────────────────────────────────────────────
        self.hyperedge_weight = self._as_float_1d(hyperedge_weight, "hyperedge_weight")
        self.node_feat = self._as_float_feat(node_feat, self.num_nodes, "node_feat")
        self.hyperedge_feat = self._as_float_feat(
            hyperedge_feat, self.num_hyperedges, "hyperedge_feat"
        )
        if self.hyperedge_weight is not None:
            self._check_len(self.hyperedge_weight, self.num_hyperedges, "hyperedge_weight")

        # ── 文本 ────────────────────────────────────────────────────
        self.node_text = self._as_str_list(node_text, self.num_nodes, "node_text")
        self.hyperedge_text = self._as_str_list(
            hyperedge_text, self.num_hyperedges, "hyperedge_text"
        )

        # ── 超图学习 ────────────────────────────────────────────────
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

        # ── 派生结构信息（懒加载）────────────────────────────────────
        self._hyperedge_ptr: Optional[np.ndarray] = (
            np.asarray(hyperedge_ptr, dtype=np.int64) if hyperedge_ptr is not None else None
        )
        self._incidence_cache = None

    # ------------------------------------------------------------------
    # 校验 / 归一化辅助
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
    # 只读属性
    # ------------------------------------------------------------------

    @property
    def num_incidences(self) -> int:
        """关联总数 = 关联矩阵非零元个数 = sum_e |e|。"""
        return int(self.hyperedge_index.shape[1])

    @property
    def is_weighted(self) -> bool:
        return self.hyperedge_weight is not None

    @property
    def density(self) -> float:
        """关联矩阵稠密度。"""
        denom = self.num_nodes * self.num_hyperedges
        return float(self.num_incidences / denom) if denom else 0.0

    # ------------------------------------------------------------------
    # 关联矩阵与结构计算
    # ------------------------------------------------------------------

    def incidence_matrix(self):
        """返回 CSR 关联矩阵 H [num_nodes, num_hyperedges]。"""
        if self._incidence_cache is None:
            self._incidence_cache = _hs.build_incidence(
                self.num_nodes, self.num_hyperedges, self.hyperedge_index
            )
        return self._incidence_cache

    def node_degrees(self) -> np.ndarray:
        """节点度 d(v)：每个节点所属的超边数量。"""
        return _hs.degrees_from_incidence(self.incidence_matrix())

    def hyperedge_cardinalities(self) -> np.ndarray:
        """超边度 δ(e)：每条超边包含的节点数量。"""
        return _hs.cardinalities_from_incidence(self.incidence_matrix())

    def hyperedges_of_node(self, node_id: int) -> List[int]:
        """节点所属超边 id 列表。"""
        H = self.incidence_matrix()
        return [int(e) for e in H.indices[H.indptr[node_id] : H.indptr[node_id + 1]]]

    def nodes_of_hyperedge(self, hedge_id: int) -> List[int]:
        """超边包含的节点 id 列表。"""
        H = self.incidence_matrix().tocsc()
        return [int(v) for v in H.indices[H.indptr[hedge_id] : H.indptr[hedge_id + 1]]]

    def is_isolated_node(self, node_id: int) -> bool:
        """孤立节点：不属于任何超边。"""
        return len(self.hyperedges_of_node(node_id)) == 0

    def structural_metadata(self) -> Dict[str, object]:
        """结构级元信息摘要。"""
        return _hs.structural_metadata(self.incidence_matrix(), self.hyperedge_weight)

    def s_connected_components(self, s: int = 1) -> Tuple[List[int], int]:
        """基于 s-连通的连通分量。"""
        return _hs.s_connected_components(self.incidence_matrix(), s)

    def s_adjacency_pairs(self, s: int = 1) -> List[Tuple[int, int]]:
        """s-邻接节点对。"""
        return _hs.s_adjacency_pairs(self.incidence_matrix(), s)

    # ------------------------------------------------------------------
    # 展开 / 投影
    # ------------------------------------------------------------------

    def to_clique(self) -> Tuple[np.ndarray, np.ndarray]:
        """团展开：返回 (edge_index[2,E], edge_weight[E]) 的普通图表示。"""
        return _hs.clique_expansion(self.incidence_matrix(), self.hyperedge_weight)

    def to_star(self) -> np.ndarray:
        """星展开：返回节点-超边二部图的 edge_index[2, nnz]。

        超边节点编号为 num_nodes + e。
        """
        return _hs.star_expansion_edge_index(
            self.num_nodes, self.num_hyperedges, self.hyperedge_index
        )

    def to_networkx(self, use_names: bool = False):
        """基于团展开导出 networkx.Graph。"""
        names = None
        if use_names and self._id2node:
            names = [self._id2node.get(i, str(i)) for i in range(self.num_nodes)]
        return _hs.to_networkx_clique(
            self.incidence_matrix(), node_names=names, weights=self.hyperedge_weight
        )

    # ------------------------------------------------------------------
    # 名称映射
    # ------------------------------------------------------------------

    def node_name(self, node_id: int) -> str:
        return self._id2node.get(int(node_id), str(node_id))

    def node_id(self, node_name: str) -> Optional[int]:
        return self._node2id.get(str(node_name))

    def hyperedge_name(self, hedge_id: int) -> str:
        return self._id2hedge.get(int(hedge_id), str(hedge_id))

    def hyperedge_id(self, hedge_name: str) -> Optional[int]:
        return self._hedge2id.get(str(hedge_name))

    # 兼容 iGraph GraphData 的命名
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

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"HyperGraphData(name={self.name!r}, num_nodes={self.num_nodes}, "
            f"num_hyperedges={self.num_hyperedges}, num_incidences={self.num_incidences})"
        )
