"""hyper_ml orchestration layer.

Exposes three capabilities to the engine service layer (shared by HTTP / MCP / Agent):

- ``HyperGraphMLModule.train``  : train a node classification model and optionally save it to disk;
- ``HyperGraphMLModule.infer``  : load a model artifact and run inference on the current hypergraph;
- ``list_models`` / ``delete_model``: model artifact management.

The long-running train operation is wrapped as an async job in layer 3 (service); this module only provides
a synchronous implementation and a progress callback, keeping responsibilities focused for independent testing.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Callable, Dict, List, Optional

from hyper_engine.hypergraph_data import HyperGraphData
from hyper_ml import artifact_store as _store
from hyper_ml.infer import infer_node_classification
from hyper_ml.trainer import train_node_classification

_SLUG_RE = re.compile(r"[^0-9a-zA-Z_-]+")


def _slug(text: str) -> str:
    cleaned = _SLUG_RE.sub("-", str(text or "").strip()).strip("-")
    return cleaned or "model"


class HyperGraphMLModule:
    def __init__(self) -> None:
        pass

    # ── Training ────────────────────────────────────────────────────

    def train(
        self,
        user_id: str,
        hg: HyperGraphData,
        request: dict,
        *,
        progress: Optional[Callable[[dict], None]] = None,
    ) -> Dict[str, object]:
        req = dict(request or {})
        model_id = req.get("model_id")
        if not model_id:
            stamp = datetime.now().strftime("%Y%m%d%H%M%S")
            model_id = _slug(f"{hg.name or 'hypergraph'}-{req.get('model', 'hgnn')}-{stamp}")
        model_id = _slug(model_id)

        if progress is not None:
            progress({"progress": 0.0, "message": "开始训练超图神经网络"})

        result = train_node_classification(
            hg,
            model=str(req.get("model", "hgnn")),
            hidden=int(req.get("hidden", 16)),
            layers=int(req.get("layers", 2)),
            dropout=float(req.get("dropout", 0.5)),
            lr=float(req.get("lr", 0.05)),
            epochs=int(req.get("epochs", 200)),
            weight_decay=float(req.get("weight_decay", 5e-4)),
            patience=int(req.get("patience", 60)),
            seed=int(req.get("seed", 42)),
            progress=progress,
        )

        params = result.pop("_params")
        history = result.pop("history", [])

        meta = {
            "model_id": model_id,
            "task": "node_classification",
            "hypergraph_name": hg.name,
            "num_nodes": hg.num_nodes,
            "num_hyperedges": hg.num_hyperedges,
            "config": result["config"],
            "data": result["data"],
            "metrics": result["metrics"],
            "best_epoch": result["best_epoch"],
            "best_val_acc": result["best_val_acc"],
        }

        saved = False
        if req.get("save", True):
            _store.save_model(user_id, model_id, params, meta)
            saved = True

        summary = {
            "success": True,
            "model_id": model_id,
            "saved": saved,
            "config": result["config"],
            "data": result["data"],
            "metrics": result["metrics"],
            "best_epoch": result["best_epoch"],
            "best_val_acc": result["best_val_acc"],
        }
        if req.get("include_history"):
            summary["history"] = history
        if progress is not None:
            progress({"progress": 1.0, "message": f"训练完成 model_id={model_id} saved={saved}"})
        return summary

    # ── Inference ───────────────────────────────────────────────────

    def infer(self, user_id: str, hg: HyperGraphData, request: dict) -> Dict[str, object]:
        req = dict(request or {})
        model_id = str(req.get("model_id", "")).strip()
        if not model_id:
            return {"success": False, "error": "缺少 model_id"}
        try:
            params, meta = _store.load_model(user_id, model_id)
        except FileNotFoundError:
            return {"success": False, "error": f"模型不存在: {model_id}"}
        try:
            return infer_node_classification(
                hg,
                params,
                meta,
                top_k=int(req.get("top_k", 20)),
                include_embeddings=bool(req.get("include_embeddings", False)),
            )
        except Exception as exc:  # noqa: BLE001 - convert all errors to structured errors
            return {"success": False, "error": f"推理失败: {exc}"}

    # ── Artifact management ─────────────────────────────────────────

    @staticmethod
    def list_models(user_id: str) -> Dict[str, object]:
        return {"success": True, "models": _store.list_models(user_id)}

    @staticmethod
    def delete_model(user_id: str, model_id: str) -> Dict[str, object]:
        removed = _store.delete_model(user_id, model_id)
        return {"success": True, "model_id": model_id, "removed": removed}
