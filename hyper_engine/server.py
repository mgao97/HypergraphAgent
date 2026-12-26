"""Hyper Engine HTTP service entry point.

Recommended way to run: ``python -m hyper_engine api``
"""

from __future__ import annotations

import uvicorn

from hyper_engine.app import create_app
from hyper_engine.env import engine_host, engine_port, ensure_data_layout, load_environment
from hyper_engine.service import HyperEngineService

load_environment()
ensure_data_layout()

service = HyperEngineService()
app = create_app(service)


def run() -> None:
    uvicorn.run(
        app,
        host=engine_host(),
        port=engine_port(),
        log_level="info",
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    run()
