"""In-memory backend: an in-process dictionary, suitable for tests and short-lived sessions."""

from __future__ import annotations

from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.storage.base import HypergraphStorageBackend


class MemoryBackend(HypergraphStorageBackend):
    def __init__(self) -> None:
        self._graphs: dict[str, HyperGraphData | None] = {}

    async def load(self, session_id: str) -> HyperGraphData | None:
        return self._graphs.get(session_id)

    async def save(self, session_id: str, hypergraph: HyperGraphData | None) -> None:
        self._graphs[session_id] = hypergraph

    async def exists(self, session_id: str) -> bool:
        return self._graphs.get(session_id) is not None
