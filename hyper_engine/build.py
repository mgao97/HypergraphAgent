"""超图构建：从文本 / 表格构造 HyperGraphData。

- ``hypergraph_from_edge_text``：解析超边列表文本，每行一条超边；
- ``hypergraph_from_rows``：从「行=超边、列=成员」的二维结构构造（供 CSV 上传复用）。

节点采用首次出现顺序分配 id，并建立 id<->名称双向映射，便于跨工具引用。
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from hyper_engine.hypergraph_data import HyperGraphData

_SPLIT_RE = re.compile(r"[\s,;\t]+")


def _tokens(line: str) -> List[str]:
    return [tok for tok in _SPLIT_RE.split(line.strip()) if tok]


def hypergraph_from_edge_text(
    text: str,
    *,
    name: str = "",
    comment_prefix: str = "#",
    dedupe: bool = True,
) -> HyperGraphData:
    """把超边列表文本解析为 HyperGraphData。

    Args:
        text: 每行一条超边，行内以空格/逗号/分号/Tab 分隔节点。
        name: 超图名称。
        comment_prefix: 以该前缀开头的行视为注释跳过。
        dedupe: 是否对同一条超边内的重复节点去重。
    """
    node2id: dict[str, int] = {}
    id2node: dict[int, str] = {}
    rows: List[List[int]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(comment_prefix):
            continue
        members: List[int] = []
        seen = set()
        for tok in _tokens(line):
            if dedupe and tok in seen:
                continue
            seen.add(tok)
            if tok not in node2id:
                nid = len(node2id)
                node2id[tok] = nid
                id2node[nid] = tok
            members.append(node2id[tok])
        if len(members) >= 2:  # 单元素行不构成超边
            rows.append(members)

    return _pack(rows, id2node, node2id, name=name)


def hypergraph_from_rows(
    rows: Iterable[Sequence],
    *,
    name: str = "",
    header: Optional[Sequence] = None,
    dedupe: bool = True,
) -> HyperGraphData:
    """从「每行一条超边」的二维结构构造超图（供 CSV 复用）。"""
    node2id: dict[str, int] = {}
    id2node: dict[int, str] = {}
    packed: List[List[int]] = []
    for row in rows:
        members: List[int] = []
        seen = set()
        for cell in row:
            tok = str(cell).strip()
            if not tok:
                continue
            if dedupe and tok in seen:
                continue
            seen.add(tok)
            if tok not in node2id:
                nid = len(node2id)
                node2id[tok] = nid
                id2node[nid] = tok
            members.append(node2id[tok])
        if len(members) >= 2:
            packed.append(members)
    hg = _pack(packed, id2node, node2id, name=name)
    if header is not None:
        hg.metadata["header"] = [str(h) for h in header]
    return hg


def _pack(
    rows: List[List[int]],
    id2node: dict,
    node2id: dict,
    *,
    name: str,
) -> HyperGraphData:
    num_nodes = len(id2node)
    num_hyperedges = len(rows)
    if num_hyperedges:
        node_col = [v for row in rows for v in row]
        hedge_col = [e for e, row in enumerate(rows) for _ in row]
        incident = np.array([node_col, hedge_col], dtype=np.int64)
    else:
        incident = np.empty((2, 0), dtype=np.int64)
    return HyperGraphData(
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        hyperedge_index=incident,
        id2node=id2node,
        node2id=node2id,
        name=name,
    )
