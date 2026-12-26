"""Hypergraph construction: build HyperGraphData from text or tables.

- ``hypergraph_from_edge_text``: parses hyperedge-list text with one hyperedge per line;
- ``hypergraph_from_rows``: builds from a two-dimensional structure (rows = hyperedges, columns = members) for reuse by CSV upload.

Nodes are assigned ids in order of first appearance, with a bidirectional id <-> name mapping for cross-tool references.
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
    """Parse hyperedge-list text into a HyperGraphData.

    Args:
        text: One hyperedge per line; nodes within a line are separated by spaces, commas, semicolons, or tabs.
        name: Hypergraph name.
        comment_prefix: Lines starting with this prefix are treated as comments and skipped.
        dedupe: Whether to deduplicate repeated nodes within the same hyperedge.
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
        if len(members) >= 2:  # A single-element row does not form a hyperedge
            rows.append(members)

    return _pack(rows, id2node, node2id, name=name)


def hypergraph_from_rows(
    rows: Iterable[Sequence],
    *,
    name: str = "",
    header: Optional[Sequence] = None,
    dedupe: bool = True,
) -> HyperGraphData:
    """Build a hypergraph from a two-dimensional structure with one hyperedge per row (for CSV reuse)."""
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
