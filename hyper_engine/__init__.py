"""HypergraphAgent Graph Engine: 超图数据领域模块。

对外暴露三块能力（均为惰性导入，避免包初始化时加载重依赖）：
- 超图数据容器与存储：HyperGraphData / hypergraph_io / storage
- 超图经典算法：HyperCompute
- 超图机器学习：hyper_ml.HyperGraphMLModule

本模块只负责"数据 + 计算 + 工具"，不依赖 Agent Runtime 或 Backend。
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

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
