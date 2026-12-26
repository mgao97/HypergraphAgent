"""Session management.

A "session" = a user's hypergraph workspace, containing:
- metadata (name, version number, name of the most recently updated hypergraph);
- the current hypergraph snapshot (persisted by the storage backend).

The session index is stored per user at ``users/{user_id}/sessions.json``, and the hypergraph snapshot key is
``{user_id}__{session_id}``, ensuring cross-user isolation.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from hyper_engine import paths
from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.storage import HypergraphStorageBackend, get_backend


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class SessionState:
    session_id: str
    user_id: str
    name: str = ""
    version: int = 0
    hypergraph_name: str = ""
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class SessionStore:
    def __init__(self, backend: Optional[HypergraphStorageBackend] = None) -> None:
        self.backend = backend or get_backend()

    # ── Index read/write ────────────────────────────────────────────

    @staticmethod
    def _index_path(user_id: str):
        return paths.user_dir(user_id) / "sessions.json"

    def _read_index(self, user_id: str) -> Dict[str, dict]:
        path = self._index_path(user_id)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _write_index(self, user_id: str, index: Dict[str, dict]) -> None:
        path = self._index_path(user_id)
        paths.ensure_dir(path.parent)
        path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ── Session lifecycle ───────────────────────────────────────────

    def list_sessions(self, user_id: str) -> List[SessionState]:
        index = self._read_index(user_id)
        states = [SessionState(**row) for row in index.values()]
        return sorted(states, key=lambda s: s.updated_at, reverse=True)

    def get(self, user_id: str, session_id: str) -> Optional[SessionState]:
        row = self._read_index(user_id).get(session_id)
        return SessionState(**row) if row else None

    def create(self, user_id: str, name: str = "") -> SessionState:
        session_id = uuid.uuid4().hex
        state = SessionState(session_id=session_id, user_id=user_id, name=name or "新会话")
        index = self._read_index(user_id)
        index[session_id] = state.to_dict()
        self._write_index(user_id, index)
        return state

    def ensure(self, user_id: str, session_id: str, name: str = "") -> SessionState:
        """Get or create a session with the caller-provided session_id (idempotent)."""
        index = self._read_index(user_id)
        row = index.get(session_id)
        if row is not None:
            return SessionState(**row)
        state = SessionState(
            session_id=session_id, user_id=user_id, name=name or f"会话 {session_id[:8]}"
        )
        index[session_id] = state.to_dict()
        self._write_index(user_id, index)
        return state

    def touch(self, user_id: str, session_id: str, **changes) -> Optional[SessionState]:
        index = self._read_index(user_id)
        row = index.get(session_id)
        if row is None:
            return None
        row.update(changes)
        row["updated_at"] = _now_iso()
        self._write_index(user_id, index)
        return SessionState(**row)

    def delete(self, user_id: str, session_id: str) -> bool:
        index = self._read_index(user_id)
        if session_id not in index:
            return False
        index.pop(session_id)
        self._write_index(user_id, index)
        return True

    # ── Hypergraph snapshots ────────────────────────────────────────

    @staticmethod
    def _key(user_id: str, session_id: str) -> str:
        return f"{user_id}__{session_id}"

    async def load_hypergraph(
        self, user_id: str, session_id: str
    ) -> Optional[HyperGraphData]:
        return await self.backend.load(self._key(user_id, session_id))

    async def save_hypergraph(
        self, user_id: str, session_id: str, hypergraph: Optional[HyperGraphData]
    ) -> SessionState:
        """Save the current hypergraph and increment the session version number."""
        await self.backend.save(self._key(user_id, session_id), hypergraph)
        state = self.get(user_id, session_id)
        if state is None:
            state = SessionState(session_id=session_id, user_id=user_id, name="新会话")
            index = self._read_index(user_id)
            index[session_id] = state.to_dict()
            self._write_index(user_id, index)
        version = state.version + 1
        name = hypergraph.name if hypergraph is not None else state.hypergraph_name
        return self.touch(
            user_id,
            session_id,
            version=version,
            hypergraph_name=name or state.hypergraph_name,
        )  # type: ignore[return-value]

    async def clear_hypergraph(self, user_id: str, session_id: str) -> None:
        await self.backend.save(self._key(user_id, session_id), None)
