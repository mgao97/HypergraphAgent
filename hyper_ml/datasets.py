"""内置超图数据集：生成带社区结构与节点标签的超图，供节点分类训练/演示。

真实超图数据集（如 Cora-CA 引文网络、DBLP 合著网络）体积较大且需下载，
本项目"轻量本地优先"，因此内置若干**可控生成器**：通过社区结构 + 特征簇
构造可学习的超图，使 HGNN 能取得显著优于随机的分类精度，便于端到端验证。

也可通过 ``register_builtin_datasets`` 把生成的数据集写入 DatasetRegistry，
从而复用 ``load_dataset`` 工具在会话中加载。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from hyper_engine.hypergraph_data import HyperGraphData


def _community_hypergraph(
    *,
    num_classes: int,
    nodes_per_class: int,
    num_features: int,
    hedges_per_class: int,
    avg_cardinality: int,
    cross_class_ratio: float,
    seed: int,
    name: str,
) -> HyperGraphData:
    """构造带社区结构的超图。

    - 节点特征：每类一个高斯簇中心，节点特征 = 中心 + 噪声；
    - 超边：以较大比例从同一社区采样成员（同质超边），少量跨类混合；
    - 标签：节点所属社区；同时给出 train/val/test 掩码。
    """
    rng = np.random.default_rng(seed)
    num_nodes = num_classes * nodes_per_class

    # 节点特征与标签
    centers = rng.normal(0.0, 1.0, size=(num_classes, num_features))
    labels = np.repeat(np.arange(num_classes), nodes_per_class).astype(np.int64)
    feats = centers[labels] + rng.normal(0.0, 0.6, size=(num_nodes, num_features))
    feats = feats.astype(np.float32)

    # 每类的成员池
    class_members = [np.where(labels == c)[0] for c in range(num_classes)]

    rows: List[List[int]] = []
    for c in range(num_classes):
        for _ in range(hedges_per_class):
            card = int(rng.integers(max(2, avg_cardinality - 1), avg_cardinality + 2))
            n_same = max(2, int(round(card * (1.0 - cross_class_ratio))))
            members = list(rng.choice(class_members[c], size=min(n_same, len(class_members[c])), replace=False))
            n_cross = card - len(members)
            if n_cross > 0:
                pool = [n for cc in range(num_classes) if cc != c for n in class_members[cc]]
                if pool:
                    members += list(rng.choice(pool, size=min(n_cross, len(pool)), replace=False))
            members = sorted(set(int(m) for m in members))
            if len(members) >= 2:
                rows.append(members)

    num_hyperedges = len(rows)
    node_col = [n for row in rows for n in row]
    hedge_col = [e for e, row in enumerate(rows) for _ in row]
    incident = np.array([node_col, hedge_col], dtype=np.int64) if rows else np.empty((2, 0), dtype=np.int64)

    # 掩码：20% 训练 / 20% 验证 / 60% 测试
    perm = rng.permutation(num_nodes)
    n_train = int(num_nodes * 0.2)
    n_val = int(num_nodes * 0.2)
    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)
    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train : n_train + n_val]] = True
    test_mask[perm[n_train + n_val :]] = True

    label_names = [f"class_{c}" for c in range(num_classes)]
    return HyperGraphData(
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        hyperedge_index=incident,
        node_feat=feats,
        node_label=labels,
        label_names=label_names,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        name=name,
        metadata={
            "source": "builtin",
            "generator": "community_hypergraph",
            "num_classes": num_classes,
            "seed": seed,
        },
    )


# 内置数据集配置表：dataset_id -> 生成参数
BUILTIN_SPECS: Dict[str, dict] = {
    "hypergraph-cora-mini": dict(
        num_classes=5, nodes_per_class=40, num_features=32,
        hedges_per_class=12, avg_cardinality=5, cross_class_ratio=0.2, seed=1,
        name="hypergraph-cora-mini",
    ),
    "hypergraph-citeseer-mini": dict(
        num_classes=6, nodes_per_class=40, num_features=48,
        hedges_per_class=10, avg_cardinality=6, cross_class_ratio=0.25, seed=7,
        name="hypergraph-citeseer-mini",
    ),
    "hypergraph-small": dict(
        num_classes=3, nodes_per_class=20, num_features=16,
        hedges_per_class=8, avg_cardinality=4, cross_class_ratio=0.15, seed=42,
        name="hypergraph-small",
    ),
}


def list_builtin() -> List[dict]:
    out = []
    for dataset_id, spec in BUILTIN_SPECS.items():
        spec = dict(spec)
        spec.pop("name", None)
        out.append({"dataset_id": dataset_id, **spec})
    return out


def build_builtin(dataset_id: str) -> HyperGraphData:
    """按内置 id 生成超图；未知 id 抛 KeyError。"""
    spec = BUILTIN_SPECS.get(dataset_id)
    if spec is None:
        raise KeyError(f"未知内置数据集: {dataset_id}（可选: {', '.join(BUILTIN_SPECS)}）")
    return _community_hypergraph(**spec)


def register_builtin_datasets(registry, *, overwrite: bool = False) -> List[str]:
    """把所有内置数据集写入 DatasetRegistry（global 作用域）。"""
    registered: List[str] = []
    for dataset_id in BUILTIN_SPECS:
        if not overwrite and registry.get(dataset_id, scope="global") is not None:
            continue
        hg = build_builtin(dataset_id)
        registry.register(
            hg,
            dataset_id,
            scope="global",
            name=dataset_id,
            description="内置社区结构超图（用于节点分类演示）",
        )
        registered.append(dataset_id)
    return registered


def ensure_builtin_dataset(registry, dataset_id: str, *, overwrite: bool = False) -> bool:
    """确保某个内置数据集已注册；返回是否新建。"""
    if not overwrite and registry.get(dataset_id, scope="global") is not None:
        return False
    hg = build_builtin(dataset_id)
    registry.register(hg, dataset_id, scope="global", name=dataset_id,
                      description="内置社区结构超图（用于节点分类演示）")
    return True
