"""存储后端工厂。

通过环境变量 ``HYPER_STORAGE_BACKEND`` 选择实现：
- ``file``   （默认）本地文件快照，轻量本地优先；
- ``memory`` 进程内存，测试用。

Neo4j / Nebula 等远端后端可在本包内继续扩展，实现同一 ABC 即可。
"""

from __future__ import annotations

import os

from hyper_engine.storage.base import HypergraphStorageBackend
from hyper_engine.storage.file_backend import FileBackend
from hyper_engine.storage.memory_backend import MemoryBackend

__all__ = ["HypergraphStorageBackend", "FileBackend", "MemoryBackend", "get_backend"]

_BACKENDS = {"file": FileBackend, "memory": MemoryBackend}


def get_backend(name: str | None = None) -> HypergraphStorageBackend:
    key = (name or os.getenv("HYPER_STORAGE_BACKEND", "file")).strip().lower()
    if key not in _BACKENDS:
        raise ValueError(f"未知的存储后端: {key}（可选: {', '.join(_BACKENDS)}）")
    return _BACKENDS[key]()
