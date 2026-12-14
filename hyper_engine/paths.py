"""HypergraphAgent Engine 的数据路径归属。

所有持久化数据统一落在 HYPERAGENT_DATA_ROOT 下，禁止在业务代码里
硬编码散落路径。目录布局：

    HYPERAGENT_DATA_ROOT/
    ├── global/
    │   └── datasets/{dataset_id}/        # 全局共享超图数据集
    └── users/{user_id}/
        ├── sessions/{session_id}/        # 会话快照（当前超图 + 历史版本）
        ├── datasets/                     # 用户私有数据集
        └── uploads/{session_id}/         # 会话上传文件
"""

from __future__ import annotations

import os
from pathlib import Path

_INVALID_PATH_CHARS = frozenset('<>:"/\\|?*')
_DEFAULT_DATA_ROOT = "data"


def data_root() -> Path:
    """解析 HYPERAGENT_DATA_ROOT（相对路径基于当前工作目录）。"""
    root = Path(os.getenv("HYPERAGENT_DATA_ROOT", _DEFAULT_DATA_ROOT))
    return root.expanduser().resolve()


def global_dir() -> Path:
    return data_root() / "global"


def global_datasets_dir() -> Path:
    return global_dir() / "datasets"


def user_dir(user_id: str) -> Path:
    return data_root() / "users" / safe_path_component(user_id)


def user_sessions_dir(user_id: str) -> Path:
    return user_dir(user_id) / "sessions"


def user_datasets_dir(user_id: str) -> Path:
    return user_dir(user_id) / "datasets"


def user_uploads_dir(user_id: str) -> Path:
    return user_dir(user_id) / "uploads"


def user_models_dir(user_id: str) -> Path:
    return user_dir(user_id) / "models"


def safe_path_component(value: str, default: str = "_") -> str:
    """把任意用户输入清洗成安全的单层路径片段。"""
    text = str(value or "").strip()
    cleaned = "".join(
        "_" if ord(ch) < 32 or ch in _INVALID_PATH_CHARS else ch for ch in text
    ).rstrip(" .")
    return cleaned or default


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
