"""Regression tests for the public API and single-source versioning."""

from __future__ import annotations


def test_version_is_single_source() -> None:
    import hyper_engine

    assert hyper_engine.__version__ == "0.1.0"
    assert "__version__" in hyper_engine.__all__


def test_engine_top_level_exports() -> None:
    from hyper_engine import HyperCompute, HyperGraphData, HyperGraphMLModule, hypergraph_io

    assert HyperGraphData.__name__ == "HyperGraphData"
    assert HyperCompute.__name__ == "HyperCompute"
    assert HyperGraphMLModule.__name__ == "HyperGraphMLModule"
    assert hasattr(hypergraph_io, "save_hypergraph_data")


def test_ml_top_level_exports() -> None:
    from hyper_ml import HyperGraphMLModule, MODELS

    assert HyperGraphMLModule.__name__ == "HyperGraphMLModule"
    assert "hgnn" in MODELS


def test_app_version_matches_package_version() -> None:
    import hyper_engine
    from hyper_engine.app import create_app

    assert create_app().version == hyper_engine.__version__
