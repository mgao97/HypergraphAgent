"""存储后端抽象。

会话当前超图的持久化契约。实现需满足：
- 以 session_id 为键；
- save(session_id, None) 表示清除该会话快照；
- 所有方法均异步，便于将来接入远端图库。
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
