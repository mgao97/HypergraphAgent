"""Storage backend abstraction.

Persistence contract for the current hypergraph of a session. Implementations must:
- use session_id as the key;
- save(session_id, None) clears that session's snapshot;
- all methods are asynchronous to ease future integration with remote graph databases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from hyper_engine.hypergraph_data import HyperGraphData


class HypergraphStorageBackend(ABC):
    @abstractmethod
    async def load(self, session_id: str) -> HyperGraphData | None:
        raise NotImplementedError

    @abstractmethod
    async def save(self, session_id: str, hypergraph: HyperGraphData | None) -> None:
        raise NotImplementedError

    @abstractmethod
    async def exists(self, session_id: str) -> bool:
        raise NotImplementedError
