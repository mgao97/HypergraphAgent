"""HyperAgent Graph Engine: 超图数据领域模块。

对外暴露三块能力：
- 超图数据容器与存储 (HyperGraphData / hypergraph_io / storage)
- 超图经典算法     (compute.HyperCompute)
- 超图机器学习     (hyper_ml.HyperGraphMLModule)

本模块只负责"数据 + 计算 + 工具"，不依赖 Agent Runtime 或 Backend。
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
