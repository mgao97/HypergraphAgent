"""Storage backend factory.

Select the implementation via the ``HYPER_STORAGE_BACKEND`` environment variable:
- ``file``   (default) local file snapshots, lightweight and local-first;
- ``memory`` in-process memory, for testing.

Remote backends such as Neo4j / Nebula can be added in this package by implementing the same ABC.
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
