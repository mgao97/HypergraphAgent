"""HypergraphAgent Graph Engine: hypergraph data domain module.

Exposes three capabilities (all lazily imported to avoid loading heavy dependencies during package initialization):
- Hypergraph data containers and storage: HyperGraphData / hypergraph_io / storage
- Classic hypergraph algorithms: HyperCompute
- Hypergraph machine learning: hyper_ml.HyperGraphMLModule

This module is responsible only for "data + computation + tools" and does not depend on the Agent Runtime or Backend.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "HyperGraphData",
    "hypergraph_io",
    "HyperCompute",
    "HyperGraphMLModule",
]

_LAZY_ATTRS = {
    "HyperGraphData": ("hyper_engine.hypergraph_data", "HyperGraphData"),
    "hypergraph_io": ("hyper_engine.io", None),
    "HyperCompute": ("hyper_engine.compute", "HyperCompute"),
    "HyperGraphMLModule": ("hyper_ml.module", "HyperGraphMLModule"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
