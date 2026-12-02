"""文件后端（本地优先默认实现）。

每个会话一个目录：``<data_root>/snapshots/<session_id>/hypergraph.json``。
写入采用"临时文件 + 原子替换"，避免进程中断留下半截文件。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from hyper_engine import paths
from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.io import load_hypergraph_data, save_hypergraph_data
from hyper_engine.storage.base import HypergraphStorageBackend

_FILENAME = "hypergraph.json"


class FileBackend(HypergraphStorageBackend):
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root is not None else paths.data_root() / "snapshots"

    def _session_dir(self, session_id: str) -> Path:
        return self.root / paths.safe_path_component(session_id)

    def _path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / _FILENAME

    async def load(self, session_id: str) -> HyperGraphData | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        return load_hypergraph_data(str(path), HyperGraphData)

    async def save(self, session_id: str, hypergraph: HyperGraphData | None) -> None:
        path = self._path(session_id)
        if hypergraph is None:
            if path.exists():
                path.unlink()
            return
        paths.ensure_dir(path.parent)
        # 保留 .json 后缀，确保 IO 层按 JSON 分支序列化
        tmp = path.parent / f"{path.stem}.tmp{path.suffix}"
        save_hypergraph_data(hypergraph, str(tmp))
        os.replace(tmp, path)

    async def exists(self, session_id: str) -> bool:
        return self._path(session_id).exists()
