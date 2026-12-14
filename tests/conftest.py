"""测试隔离：把持久化数据重定向到临时目录，避免污染仓库内的 data/。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    monkeypatch.setenv("HYPERAGENT_DATA_ROOT", str(root))
    return root
