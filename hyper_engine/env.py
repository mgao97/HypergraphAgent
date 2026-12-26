"""Environment loading and lightweight configuration validation.

Deliberately keeps zero heavy dependencies: only .env loading and key path creation, without pydantic-settings.
"""

from __future__ import annotations

import os
from pathlib import Path

from hyper_engine import paths

_ENV_LOADED = False


def load_environment() -> None:
    """Load .env from the current working directory or an ancestor without overriding existing variables."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    try:
        from dotenv import find_dotenv, load_dotenv

        # Resolve relative to the caller's working directory rather than the
        # installed package location. This keeps the same .env workflow for
        # editable installs and for a plain pip-installed wheel.
        env_file = find_dotenv(usecwd=True)
        if env_file:
            load_dotenv(env_file, override=False)
    except Exception:  # pragma: no cover - silently degrade when dotenv is missing
        pass
    _ENV_LOADED = True


def ensure_data_layout() -> None:
    """Create the data root directory skeleton; idempotent."""
    paths.ensure_dir(paths.global_datasets_dir())


def engine_host() -> str:
    return os.getenv("HYPER_ENGINE_HOST", "127.0.0.1")


def engine_port() -> int:
    return int(os.getenv("HYPER_ENGINE_PORT", "21121"))


def engine_api_key() -> str:
    """Engine access token (optional).

    Leave empty to disable authentication (suitable only for local or trusted intranet use); once set, all HTTP endpoints
    must carry the same token (`X-API-Key` or `Authorization: Bearer`),
    which is the minimum security requirement when exposing the service to external networks.
    """
    return os.getenv("HYPER_ENGINE_API_KEY", "").strip()


def mcp_port() -> int:
    return int(os.getenv("HYPER_MCP_PORT", "21122"))


def job_progress_db() -> Path:
    return paths.data_root() / "progress.sqlite3"
