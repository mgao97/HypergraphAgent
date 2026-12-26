"""hyper_ml: hypergraph machine learning module (lightweight numpy / scipy implementation, no torch dependency).

Aligned with iGraph ``graph_data_service/graph_ml``, but designed for hypergraphs:

- ``operators``      hypergraph convolution operators (HGNN / HyperGCN / HNHN / UniGNN)
- ``model``          trainable pure-numpy two-layer hypergraph neural network (manual backpropagation)
- ``trainer``        node classification training loop (Adam + early stopping)
- ``infer``          inference: node embeddings and predicted labels
- ``metrics``        classification metrics (accuracy / macro-F1 / confusion matrix)
- ``datasets``       built-in hypergraph dataset generation and loading (including citation-style data generators)
- ``artifact_store`` persistence and loading of model artifacts (parameters + metadata)
- ``module``         orchestration layer: wraps the above capabilities as train / infer entry points

Design principle: avoid deep learning frameworks and implement forward and backward propagation with numpy,
providing genuine hypergraph neural network training in a "lightweight, local-first" form.
"""

from __future__ import annotations

from hyper_ml.operators import MODELS, hypergraph_conv, hypergraph_operator

__all__ = [
    "MODELS",
    "hypergraph_conv",
    "hypergraph_operator",
    "HyperGraphMLModule",
]


def __getattr__(name: str):
    if name == "HyperGraphMLModule":
        from hyper_ml.module import HyperGraphMLModule

        globals()[name] = HyperGraphMLModule
        return HyperGraphMLModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
