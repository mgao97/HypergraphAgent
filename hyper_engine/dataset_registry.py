"""Dataset registry.

A dataset = one directory containing ``meta.json`` and a hypergraph file (default ``hypergraph.json``).
Two scopes:
- ``global``: ``global/datasets/{dataset_id}/``, globally shared;
- ``user``  : ``users/{user_id}/datasets/{dataset_id}/``, private to a user.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import List, Optional

from hyper_engine import paths
from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.io import load_hypergraph_data, save_hypergraph_data

META_FILE = "meta.json"
DEFAULT_HYPERGRAPH_FILE = "hypergraph.json"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class DatasetEntry:
    dataset_id: str
    name: str
    scope: str = "global"
    owner: str = ""
    description: str = ""
    hypergraph_file: str = DEFAULT_HYPERGRAPH_FILE
    num_nodes: int = 0
    num_hyperedges: int = 0
    created_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class DatasetRegistry:
    def __init__(self, root=None) -> None:
        self._root = root  # For overriding in tests; normally determined by paths

    # ── Directory resolution ────────────────────────────────────────

    def _scope_dir(self, scope: str, user_id: Optional[str]):
        if self._root is not None:
            return self._root / scope
        if scope == "global":
            return paths.global_datasets_dir()
        if scope == "user":
            if not user_id:
                raise ValueError("user 作用域必须提供 user_id")
            return paths.user_datasets_dir(user_id)
        raise ValueError(f"未知的作用域: {scope}")

    def _dataset_dir(self, dataset_id: str, scope: str, user_id: Optional[str]):
        return self._scope_dir(scope, user_id) / paths.safe_path_component(dataset_id)

    # ── Listing / reading ───────────────────────────────────────────

    def list_datasets(
        self, scope: str = "global", user_id: Optional[str] = None
    ) -> List[DatasetEntry]:
        base = self._scope_dir(scope, user_id)
        if not base.exists():
            return []
        out: List[DatasetEntry] = []
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            entry = self._read_meta(child)
            if entry is not None:
                out.append(entry)
        return out

    def get(
        self, dataset_id: str, scope: str = "global", user_id: Optional[str] = None
    ) -> Optional[DatasetEntry]:
        return self._read_meta(self._dataset_dir(dataset_id, scope, user_id))

    def load(
        self, dataset_id: str, scope: str = "global", user_id: Optional[str] = None
    ) -> HyperGraphData:
        entry = self.get(dataset_id, scope, user_id)
        if entry is None:
            raise FileNotFoundError(f"数据集不存在: {dataset_id} (scope={scope})")
        path = self._dataset_dir(dataset_id, scope, user_id) / entry.hypergraph_file
        return load_hypergraph_data(str(path), HyperGraphData)

    # ── Writing ─────────────────────────────────────────────────────

    def register(
        self,
        hypergraph: HyperGraphData,
        dataset_id: str,
        *,
        scope: str = "global",
        user_id: Optional[str] = None,
        name: str = "",
        description: str = "",
    ) -> DatasetEntry:
        target = self._dataset_dir(dataset_id, scope, user_id)
        paths.ensure_dir(target)
        save_hypergraph_data(hypergraph, str(target / DEFAULT_HYPERGRAPH_FILE))
        entry = DatasetEntry(
            dataset_id=dataset_id,
            name=name or dataset_id,
            scope=scope,
            owner=user_id or "",
            description=description,
            hypergraph_file=DEFAULT_HYPERGRAPH_FILE,
            num_nodes=hypergraph.num_nodes,
            num_hyperedges=hypergraph.num_hyperedges,
            created_at=_now_iso(),
        )
        (target / META_FILE).write_text(
            json.dumps(entry.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return entry

    def delete(
        self, dataset_id: str, scope: str = "global", user_id: Optional[str] = None
    ) -> bool:
        target = self._dataset_dir(dataset_id, scope, user_id)
        if not target.exists():
            return False
        for child in target.iterdir():
            child.unlink()
        target.rmdir()
        return True

    # ── Internals ───────────────────────────────────────────────────

    @staticmethod
    def _read_meta(dataset_dir) -> Optional[DatasetEntry]:
        meta_path = dataset_dir / META_FILE
        if not meta_path.exists():
            return None
        try:
            row = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(row, dict):
            return None
        return DatasetEntry(
            dataset_id=str(row.get("dataset_id", dataset_dir.name)),
            name=str(row.get("name", dataset_dir.name)),
            scope=str(row.get("scope", "global")),
            owner=str(row.get("owner", "")),
            description=str(row.get("description", "")),
            hypergraph_file=str(row.get("hypergraph_file", DEFAULT_HYPERGRAPH_FILE)),
            num_nodes=int(row.get("num_nodes", 0)),
            num_hyperedges=int(row.get("num_hyperedges", 0)),
            created_at=str(row.get("created_at", "")),
        )
