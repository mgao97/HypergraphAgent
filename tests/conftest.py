"""Test isolation: redirect persisted data to a temporary directory to avoid polluting the repository's data/."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    monkeypatch.setenv("HYPERAGENT_DATA_ROOT", str(root))
    return root
