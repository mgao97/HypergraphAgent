"""Hypergraph node classification training.

Preprocess HyperGraphData into (features X, labels y, train/val/test masks), build the hypergraph
propagation operator Theta, instantiate ``HypergraphNN``, train with Adam, and perform early stopping on the validation set.
Training progress is reported through the ``progress`` callback for integration with async-job progress storage.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from hyper_engine.hypergraph_data import HyperGraphData
from hyper_ml import metrics as _metrics
from hyper_ml.model import Adam, HypergraphNN
from hyper_ml.operators import MODELS, hypergraph_operator

ProgressFn = Optional[Callable[[dict], None]]


# ── Preprocessing ──────────────────────────────────────────────────


def resolve_features(hg: HyperGraphData, *, dim: int = 16) -> Tuple[np.ndarray, str]:
    """Resolve node features.

    Priority: ``node_feat`` > incidence-matrix spectral embeddings (SVD) > identity-matrix fallback.
    """
    if hg.node_feat is not None and hg.node_feat.size:
        X = np.asarray(hg.node_feat, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X, "node_feat"

    n, m = hg.num_nodes, hg.num_hyperedges
    if n == 0:
        return np.zeros((0, 1), dtype=np.float64), "empty"
    H = hg.incidence_matrix().astype(np.float64)
    k = int(min(dim, max(1, min(n, m) - 1)))
    if m >= 2 and k >= 1:
        try:
            from scipy.sparse.linalg import svds

            U, S, _ = svds(H, k=k)
            order = np.argsort(-S)
            emb = U[:, order] * S[order]
            return emb.astype(np.float64), "spectral_embedding"
        except Exception:  # noqa: BLE001 - fall back when the data is too small
            pass
    # Fallback: degree + identity-matrix signal
    deg = hg.node_degrees().astype(np.float64).reshape(-1, 1)
    return deg, "degree"


def encode_labels(hg: HyperGraphData) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Encode node_label as int indices; return (y, label_names, labeled_mask)."""
    if hg.node_label is None:
        raise ValueError("超图没有 node_label，无法进行节点分类训练")
    raw = np.asarray(hg.node_label)
    n = hg.num_nodes

    if raw.ndim == 2:  # one-hot
        y = np.argmax(raw, axis=1).astype(np.int64)
        names = hg.label_names or [str(i) for i in range(raw.shape[1])]
        return y, list(names), np.ones(n, dtype=bool)

    if raw.dtype.kind in ("U", "S", "O"):
        uniques = {}
        for v in raw:
            s = str(v)
            if s not in uniques:
                uniques[s] = len(uniques)
        names = hg.label_names or sorted(uniques, key=lambda k: uniques[k])
        idx_of = {name: i for i, name in enumerate(names)}
        y = np.array([idx_of.get(str(v), -1) for v in raw], dtype=np.int64)
        return y, list(names), y >= 0

    y = raw.reshape(-1).astype(np.int64)
    names = hg.label_names or [str(i) for i in range(int(y.max()) + 1)]
    return y, list(names), np.ones(n, dtype=bool)


def build_masks(hg: HyperGraphData, y: np.ndarray, *, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_mask, val_mask, test_mask); split 20/20/60 when no explicit masks are provided."""
    n = hg.num_nodes
    if hg.train_mask is not None and hg.test_mask is not None:
        train = np.asarray(hg.train_mask, dtype=bool)
        test = np.asarray(hg.test_mask, dtype=bool)
        val = np.asarray(hg.val_mask, dtype=bool) if hg.val_mask is not None else np.zeros(n, dtype=bool)
        if not val.any():  # Carve out 20% of the training set for validation
            idx = np.where(train)[0]
            rng = np.random.default_rng(seed)
            rng.shuffle(idx)
            cut = max(1, len(idx) // 5) if len(idx) > 5 else 0
            val = np.zeros(n, dtype=bool)
            val[idx[:cut]] = True
            train = train.copy()
            train[idx[:cut]] = False
        return train, val, test

    labeled = np.where(y >= 0)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(labeled)
    total = len(labeled)
    n_train = max(1, int(total * 0.2))
    n_val = max(1, int(total * 0.2))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[labeled[:n_train]] = True
    val[labeled[n_train : n_train + n_val]] = True
    test[labeled[n_train + n_val :]] = True
    if not test.any():  # Fallback for extremely small datasets
        test = train.copy()
    return train, val, test


# ── Training ───────────────────────────────────────────────────────


def train_node_classification(
    hg: HyperGraphData,
    *,
    model: str = "hgnn",
    hidden: int = 16,
    layers: int = 2,
    dropout: float = 0.5,
    lr: float = 0.05,
    epochs: int = 200,
    weight_decay: float = 5e-4,
    patience: int = 60,
    seed: int = 42,
    progress: ProgressFn = None,
) -> Dict[str, object]:
    """Train the node classification model and return metrics and configuration."""
    model = (model or "hgnn").lower()
    if model not in MODELS:
        raise ValueError(f"未知模型: {model}（可选: {', '.join(MODELS)}）")

    if hg.num_nodes == 0 or hg.num_hyperedges == 0:
        raise ValueError("超图为空，无法训练")

    X, feat_source = resolve_features(hg)
    y, label_names, labeled = encode_labels(hg)
    train_mask, val_mask, test_mask = build_masks(hg, y, seed=seed)
    train_mask = train_mask & labeled
    val_mask = val_mask & labeled
    test_mask = test_mask & labeled
    if int(train_mask.sum()) == 0:
        raise ValueError("训练集为空，请检查标签或掩码")

    num_classes = len(label_names)
    H = hg.incidence_matrix().tocsr()
    weights = hg.hyperedge_weight.astype(np.float64) if hg.hyperedge_weight is not None else None
    theta = hypergraph_operator(H, weights, "hgnn" if model == "hnhn" else model)

    net = HypergraphNN(
        theta, X.shape[1], num_classes,
        hidden=hidden, layers=layers, dropout=dropout, seed=seed,
    )
    opt = Adam(net.get_params(), lr=lr, weight_decay=weight_decay)

    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]

    best_val = -1.0
    best_params = [w.copy() for w in net.Ws]
    best_epoch = 0
    wait = 0
    history: List[dict] = []

    for epoch in range(1, int(epochs) + 1):
        loss, grads = net.loss_and_grad(X, y, train_idx)
        opt.step(grads)

        if val_idx.size:
            val_pred = np.argmax(net.logits(X)[val_idx], axis=1)
            val_acc = _metrics.accuracy(y[val_idx], val_pred)
        else:
            val_acc = 0.0
        train_pred = np.argmax(net.logits(X)[train_idx], axis=1)
        train_acc = _metrics.accuracy(y[train_idx], train_pred)

        history.append({"epoch": epoch, "loss": round(float(loss), 4),
                        "train_acc": round(float(train_acc), 4),
                        "val_acc": round(float(val_acc), 4)})

        if progress is not None:
            progress({
                "progress": round(epoch / int(epochs), 4),
                "message": f"epoch {epoch}/{epochs} loss={loss:.4f} val_acc={val_acc:.4f}",
                "epoch": epoch,
                "loss": round(float(loss), 4),
                "val_acc": round(float(val_acc), 4),
            })

        if val_acc > best_val + 1e-6:
            best_val = float(val_acc)
            best_params = [w.copy() for w in net.Ws]
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= int(patience):
                break

    net.set_params(best_params)

    def _eval(idx: np.ndarray) -> dict:
        if idx.size == 0:
            return {"accuracy": 0.0, "macro_f1": 0.0, "num_nodes": 0}
        pred = np.argmax(net.logits(X)[idx], axis=1)
        return {
            "accuracy": round(_metrics.accuracy(y[idx], pred), 4),
            "macro_f1": round(_metrics.macro_f1(y[idx], pred, num_classes), 4),
            "num_nodes": int(idx.size),
        }

    result = {
        "success": True,
        "metrics": {"train": _eval(train_idx), "val": _eval(val_idx), "test": _eval(test_idx)},
        "config": {
            "model": model, "hidden": int(hidden), "layers": int(layers),
            "dropout": float(dropout), "lr": float(lr), "epochs": int(epochs),
            "weight_decay": float(weight_decay), "patience": int(patience), "seed": int(seed),
        },
        "data": {
            "num_nodes": hg.num_nodes,
            "num_hyperedges": hg.num_hyperedges,
            "num_features": int(X.shape[1]),
            "feature_source": feat_source,
            "num_classes": num_classes,
            "label_names": label_names,
        },
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val, 4),
        "history": history,
        "_params": net.get_params(),
    }
    return result
