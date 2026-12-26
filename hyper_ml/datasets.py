"""Built-in hypergraph datasets: generate hypergraphs with community structure and node labels for node classification training/demos.

Real hypergraph datasets (such as the Cora-CA citation network and the DBLP co-authorship network) are large and require downloads.
This project is "lightweight and local-first", so it includes several **controllable generators**: they combine community structure + feature clusters
to construct learnable hypergraphs, enabling HGNN to achieve classification accuracy significantly better than random and supporting end-to-end validation.

Generated datasets can also be written to DatasetRegistry via ``register_builtin_datasets``,
then loaded in a session with the ``load_dataset`` tool.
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
    """Construct a hypergraph with community structure.

    - Node features: one Gaussian cluster center per class; node features = center + noise;
    - Hyperedges: sample members mostly from the same community (homophilic hyperedges), with a small amount of cross-class mixing;
    - Labels: the community a node belongs to; also provide train/val/test masks.
    """
    rng = np.random.default_rng(seed)
    num_nodes = num_classes * nodes_per_class

    # Node features and labels
    centers = rng.normal(0.0, 1.0, size=(num_classes, num_features))
    labels = np.repeat(np.arange(num_classes), nodes_per_class).astype(np.int64)
    feats = centers[labels] + rng.normal(0.0, 0.6, size=(num_nodes, num_features))
    feats = feats.astype(np.float32)

    # Member pool for each class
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

    # Masks: 20% train / 20% validation / 60% test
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


# Built-in dataset configuration table: dataset_id -> generation parameters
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
    """Generate a hypergraph for a built-in id; raise KeyError for an unknown id."""
    spec = BUILTIN_SPECS.get(dataset_id)
    if spec is None:
        raise KeyError(f"未知内置数据集: {dataset_id}（可选: {', '.join(BUILTIN_SPECS)}）")
    return _community_hypergraph(**spec)


def register_builtin_datasets(registry, *, overwrite: bool = False) -> List[str]:
    """Write all built-in datasets to DatasetRegistry (global scope)."""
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
    """Ensure a built-in dataset is registered; return whether it was newly created."""
    if not overwrite and registry.get(dataset_id, scope="global") is not None:
        return False
    hg = build_builtin(dataset_id)
    registry.register(hg, dataset_id, scope="global", name=dataset_id,
                      description="内置社区结构超图（用于节点分类演示）")
    return True
