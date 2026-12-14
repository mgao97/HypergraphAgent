"""hyper_ml: 超图机器学习模块（numpy / scipy 轻量实现，无 torch 依赖）。

对齐 iGraph ``graph_data_service/graph_ml`` 的定位，但面向超图：

- ``operators``      超图卷积算子（HGNN / HyperGCN / HNHN / UniGNN）
- ``model``          纯 numpy 可训练的两层超图神经网络（手动反向传播）
- ``trainer``        节点分类训练循环（Adam + 早停）
- ``infer``          推理：节点嵌入与预测标签
- ``metrics``        分类指标（accuracy / macro-F1 / 混淆矩阵）
- ``datasets``       内置超图数据集生成与加载（含引文式数据生成器）
- ``artifact_store`` 模型工件（参数 + 元信息）落盘与读取
- ``module``         编排层：把上述能力封装为 train / infer 入口

设计原则：不引入深度学习框架，用 numpy 实现前向与反向传播，
使得在"轻量本地优先"的形态下依然具备真实的超图神经网络训练能力。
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
