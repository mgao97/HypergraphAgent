"""Regression tests for the pip-friendly CLI helpers (init and cwd-relative .env loading)."""

from __future__ import annotations

import os
from pathlib import Path

from hyper_engine import env as env_module
from hyper_engine.__main__ import _init_env


def test_init_creates_env_and_refuses_to_overwrite(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert _init_env([]) == 0
    target = tmp_path / ".env"
    assert target.is_file()
    text = target.read_text(encoding="utf-8")
    assert "HYPER_LLM_BASE_URL=" in text
    assert "HYPER_ENGINE_URL=http://127.0.0.1:21121" in text

    target.write_text("CUSTOM=value\n", encoding="utf-8")
    assert _init_env([]) == 1
    assert target.read_text(encoding="utf-8") == "CUSTOM=value\n"
    assert _init_env(["--force"]) == 0
    assert "HYPER_LLM_BASE_URL=" in target.read_text(encoding="utf-8")


def test_load_environment_reads_env_from_current_working_directory(tmp_path: Path, monkeypatch) -> None:
    var = "HYPER_TEST_DOTENV_FROM_CWD"
    monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text(f"{var}=loaded-from-cwd\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env_module, "_ENV_LOADED", False)

    env_module.load_environment()

    assert os.getenv(var) == "loaded-from-cwd"
