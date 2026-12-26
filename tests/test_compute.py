"""Minimal regression tests for classical hypergraph algorithms."""

from __future__ import annotations

import numpy as np

from hyper_engine.compute import HyperCompute
from hyper_engine.hypergraph_data import HyperGraphData


def make_hypergraph() -> HyperGraphData:
    index = np.array([[0, 1, 1, 2, 2, 3], [0, 0, 1, 1, 2, 2]], dtype=np.int64)
    return HyperGraphData(num_nodes=4, hyperedge_index=index)


def test_node_degrees() -> None:
    result = HyperCompute.compute_node_degrees(make_hypergraph(), {})
    assert result["success"] is True
    assert result["stats"]["mean"] == 1.5


def test_hypergraph_info() -> None:
    info = HyperCompute.get_hypergraph_info(make_hypergraph(), {})
    assert info["success"] is True
    assert info["num_nodes"] == 4
    assert info["num_hyperedges"] == 3
    assert info["num_incidences"] == 6


def test_empty_graph_is_safe() -> None:
    empty = HyperGraphData(num_nodes=0, hyperedge_index=np.zeros((2, 0), dtype=np.int64))
    info = HyperCompute.get_hypergraph_info(empty, {})
    assert info["success"] is True
