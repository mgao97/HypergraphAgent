"""超图神经网络模型工件的持久化。

模型工件 = ``users/{user_id}/models/{model_id}/`` 目录，内含：

- ``params.npz``：各层权重 ``W0`` / ``W1`` / ...（numpy 原生格式）；
- ``meta.json``：结构超参与训练指标（模型名、层数、维度、标签映射、metrics）。

从而支持"训练一次、多次推理"，并让 agent 能在会话间复用模型。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hyper_engine import paths

PARAMS_FILE = "params.npz"
META_FILE = "meta.json"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _model_dir(user_id: str, model_id: str):
    return paths.user_models_dir(user_id) / paths.safe_path_component(model_id)


def save_model(
    user_id: str,
    model_id: str,
    params: List[np.ndarray],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """保存模型参数与元信息，返回完整 meta（含 model_id / created_at）。"""
    target = paths.ensure_dir(_model_dir(user_id, model_id))
    payload = {f"W{i}": np.asarray(w, dtype=np.float64) for i, w in enumerate(params)}
    np.savez(str(target / PARAMS_FILE), **payload)

    record = dict(meta)
    record.setdefault("model_id", model_id)
    record.setdefault("created_at", _now_iso())
    (target / META_FILE).write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return record


def load_model(user_id: str, model_id: str) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """读取模型参数与元信息；不存在时抛 FileNotFoundError。"""
    target = _model_dir(user_id, model_id)
    params_path = target / PARAMS_FILE
    meta_path = target / META_FILE
    if not params_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"模型不存在: {model_id}")
    raw = np.load(str(params_path), allow_pickle=True)
    keys = sorted((k for k in raw.files), key=lambda k: int(k[1:]) if k[1:].isdigit() else 0)
    params = [raw[k] for k in keys]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return params, meta


def exists(user_id: str, model_id: str) -> bool:
    target = _model_dir(user_id, model_id)
    return (target / PARAMS_FILE).exists() and (target / META_FILE).exists()


def list_models(user_id: str) -> List[Dict[str, Any]]:
    """列出该用户全部模型工件（按创建时间倒序）。"""
    base = paths.user_models_dir(user_id)
    if not base.exists():
        return []
    out: List[Dict[str, Any]] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        meta_path = child / META_FILE
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta.setdefault("model_id", child.name)
        out.append(meta)
    out.sort(key=lambda m: str(m.get("created_at", "")), reverse=True)
    return out


def delete_model(user_id: str, model_id: str) -> bool:
    target = _model_dir(user_id, model_id)
    if not target.exists():
        return False
    for child in target.iterdir():
        child.unlink()
    target.rmdir()
    return True


def get_meta(user_id: str, model_id: str) -> Optional[Dict[str, Any]]:
    meta_path = _model_dir(user_id, model_id) / META_FILE
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
