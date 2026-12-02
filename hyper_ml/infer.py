"""超图神经网络推理：加载模型参数，对当前超图做节点分类与嵌入。

与 ``trainer`` 的预处理保持一致（同样的特征解析与传播算子构造），
因此"训练得到的参数"能直接用于推理。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from hyper_engine.hypergraph_data import HyperGraphData
from hyper_ml import metrics as _metrics
from hyper_ml.model import HypergraphNN, _softmax
from hyper_ml.operators import MODELS, hypergraph_operator
from hyper_ml.trainer import encode_labels, resolve_features


def build_network(hg: HyperGraphData, config: dict, num_features: int, num_classes: int) -> HypergraphNN:
    """按训练配置重建网络结构（不含训练得到的权重）。"""
    model = str(config.get("model", "hgnn")).lower()
    if model not in MODELS:
        model = "hgnn"
    H = hg.incidence_matrix().tocsr()
    weights = hg.hyperedge_weight.astype(np.float64) if hg.hyperedge_weight is not None else None
    theta = hypergraph_operator(H, weights, "hgnn" if model == "hnhn" else model)
    return HypergraphNN(
        theta,
        int(num_features),
        int(num_classes),
        hidden=int(config.get("hidden", 16)),
        layers=int(config.get("layers", 2)),
        dropout=0.0,
        seed=int(config.get("seed", 42)),
    )


def infer_node_classification(
    hg: HyperGraphData,
    params: List[np.ndarray],
    meta: dict,
    *,
    top_k: int = 20,
    include_embeddings: bool = False,
) -> Dict[str, object]:
    """对当前超图做节点分类推理。"""
    config = dict(meta.get("config", {}))
    data_info = dict(meta.get("data", {}))
    try:
        label_names = list(data_info.get("label_names") or [])
    except Exception:  # noqa: BLE001
        label_names = []

    X, feat_source = resolve_features(hg)
    expected_features = int(data_info.get("num_features", X.shape[1]))
    if X.shape[1] != expected_features:
        raise ValueError(
            f"特征维度不匹配：模型期望 {expected_features}，当前解析得到 {X.shape[1]}"
            f"（特征来源={feat_source}）。请确认加载的超图与训练时一致。"
        )

    num_classes = int(data_info.get("num_classes", len(label_names) or 1))
    if not label_names:
        label_names = [str(i) for i in range(num_classes)]

    net = build_network(hg, config, X.shape[1], num_classes)
    net.set_params(params)

    logits = net.logits(X)
    probs = _softmax(logits)
    pred = np.argmax(logits, axis=1)

    order = np.argsort(-probs.max(axis=1))
    preview = []
    for i in order[: max(1, int(top_k))]:
        preview.append({
            "node_id": int(i),
            "node_name": hg.node_name(int(i)),
            "predicted_class": label_names[int(pred[i])],
            "confidence": round(float(probs[i, pred[i]]), 4),
        })

    result: Dict[str, object] = {
        "success": True,
        "model_id": meta.get("model_id", ""),
        "num_nodes": hg.num_nodes,
        "num_classes": num_classes,
        "label_names": label_names,
        "feature_source": feat_source,
        "predictions_preview": preview,
    }

    # 若当前超图带标签，则同时输出评估指标
    try:
        y, _, labeled = encode_labels(hg)
        idx = np.where((y >= 0) & labeled)[0]
        if idx.size:
            result["evaluation"] = {
                "accuracy": round(_metrics.accuracy(y[idx], pred[idx]), 4),
                "macro_f1": round(_metrics.macro_f1(y[idx], pred[idx], num_classes), 4),
                "num_labeled": int(idx.size),
            }
    except Exception:  # noqa: BLE001 - 无标签时跳过评估
        pass

    if include_embeddings:
        emb = net.embed(X)
        result["embeddings"] = {
            "shape": list(emb.shape),
            "preview": [[round(float(v), 4) for v in row] for row in emb[:top_k]],
        }
    return result
