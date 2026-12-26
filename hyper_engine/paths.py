"""Data path ownership for the HypergraphAgent Engine.

All persistent data lives under HYPERAGENT_DATA_ROOT; scattered hard-coded paths are
forbidden in business code. Directory layout:

    HYPERAGENT_DATA_ROOT/
    ├── global/
    │   └── datasets/{dataset_id}/        # Globally shared hypergraph datasets
    └── users/{user_id}/
        ├── sessions/{session_id}/        # Session snapshots (current hypergraph + historical versions)
        ├── datasets/                     # User-private datasets
        └── uploads/{session_id}/         # Files uploaded in the session
"""

from __future__ import annotations

import os
from pathlib import Path

_INVALID_PATH_CHARS = frozenset('<>:"/\\|?*')
_DEFAULT_DATA_ROOT = "data"


def data_root() -> Path:
    """Resolve HYPERAGENT_DATA_ROOT (relative paths are based on the current working directory)."""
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
    """Sanitize arbitrary user input into a safe single path component."""
    text = str(value or "").strip()
    cleaned = "".join(
        "_" if ord(ch) < 32 or ch in _INVALID_PATH_CHARS else ch for ch in text
    ).rstrip(" .")
    return cleaned or default


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
