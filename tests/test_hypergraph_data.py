"""Minimal regression tests for the hypergraph data container and IO."""

from __future__ import annotations

import numpy as np
import pytest

from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.io import load_hypergraph_data, save_hypergraph_data


def make_hypergraph() -> HyperGraphData:
    index = np.array([[0, 1, 1, 2, 2, 3], [0, 0, 1, 1, 2, 2]], dtype=np.int64)
    return HyperGraphData(num_nodes=4, hyperedge_index=index)


def test_construction() -> None:
    hg = make_hypergraph()
    assert hg.num_nodes == 4
    assert hg.num_hyperedges == 3
    assert hg.hyperedge_index.shape == (2, 6)


def test_roundtrip_json(tmp_path) -> None:
    hg = make_hypergraph()
    path = tmp_path / "hg.json"
    save_hypergraph_data(hg, str(path))
    restored = load_hypergraph_data(str(path), HyperGraphData)
    assert restored.num_nodes == hg.num_nodes
    assert restored.num_hyperedges == hg.num_hyperedges
    np.testing.assert_array_equal(restored.hyperedge_index, hg.hyperedge_index)


def test_invalid_index_rejected() -> None:
    with pytest.raises(Exception):
        HyperGraphData(num_nodes=2, hyperedge_index=np.array([[0, 5], [0, 0]], dtype=np.int64))
