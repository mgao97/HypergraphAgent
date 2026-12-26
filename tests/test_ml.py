"""Minimal regression tests for hypergraph machine learning training and inference."""

from __future__ import annotations

from hyper_ml.datasets import build_builtin, list_builtin
from hyper_ml.module import HyperGraphMLModule


def test_train_smoke() -> None:
    dataset_id = list_builtin()[0]["dataset_id"]
    hypergraph = build_builtin(dataset_id)
    module = HyperGraphMLModule()
    result = module.train(
        "user-1",
        hypergraph,
        {"epochs": 2, "patience": 1, "hidden": 4, "save": False},
    )
    assert result["success"] is True
    assert result["saved"] is False
    assert "metrics" in result


def test_train_and_infer_roundtrip() -> None:
    dataset_id = list_builtin()[0]["dataset_id"]
    hypergraph = build_builtin(dataset_id)
    module = HyperGraphMLModule()
    trained = module.train(
        "user-1",
        hypergraph,
        {"epochs": 2, "patience": 1, "hidden": 4, "model_id": "smoke-model"},
    )
    assert trained["saved"] is True
    inferred = module.infer("user-1", hypergraph, {"model_id": "smoke-model"})
    assert inferred["success"] is True
