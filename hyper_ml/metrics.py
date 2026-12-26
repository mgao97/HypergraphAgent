"""Classification evaluation metrics (numpy implementation, no scikit-learn dependency)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Overall accuracy."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: Optional[int] = None
) -> np.ndarray:
    """Confusion matrix [C, C]; rows = true classes, columns = predicted classes."""
    y_true = np.asarray(y_true).reshape(-1).astype(np.int64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.int64)
    if num_classes is None:
        size = int(max(y_true.max(initial=-1), y_pred.max(initial=-1))) + 1
        num_classes = max(1, size)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: Optional[int] = None) -> float:
    """Macro-averaged F1 (arithmetic mean of per-class F1, ignoring classes with no samples)."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    f1s = []
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, label_names: Optional[list] = None
) -> Dict[str, object]:
    """Summarize classification metrics: accuracy / macro_f1 / confusion matrix / per-class metrics."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    num_classes = len(label_names) if label_names else None
    cm = confusion_matrix(y_true, y_pred, num_classes)
    per_class = []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append(
            {
                "class_id": c,
                "class_name": label_names[c] if label_names and c < len(label_names) else str(c),
                "support": tp + fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
    return {
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": round(macro_f1(y_true, y_pred, num_classes), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }
