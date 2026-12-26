"""HypergraphAgent quickstart (source checkout).

Load a built-in hypergraph, print its summary and top-degree nodes, train an HGNN and run inference.
No LLM is involved.

For the pip-only path (no source tree), prefer the packaged demo instead:
    python -m hyper_engine demo

Usage from a repo checkout (one terminal; engine in the background):

    # optional: create .env so HYPER_ENGINE_* / HYPER_ENGINE_URL are picked up automatically
    python -m hyper_engine init

    # start the engine in the background (Linux / macOS / WSL)
    python -m hyper_engine api >engine.log 2>&1 &
    # Windows PowerShell: Start-Process ... -m hyper_engine api  (see README Get started)

    # wait until healthy, then run this script
    curl -fsS http://127.0.0.1:21121/health
    python examples/quickstart.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_service.client import EngineClient  # noqa: E402


def show(label: str, payload: dict) -> None:
    print(f"\n{label}")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


async def main() -> int:
    base_url = os.getenv("HYPER_ENGINE_URL", "http://127.0.0.1:21121")
    client = EngineClient(base_url, user_id="quickstart", session_id="quickstart")
    try:
        try:
            health = await client.health()
        except Exception as exc:  # noqa: BLE001
            print(f"Cannot reach the engine at {base_url}: {exc}")
            print("Start it first: python -m hyper_engine api")
            print("Or use the packaged demo: python -m hyper_engine demo")
            return 1

        print(f"Engine: {base_url} ({health.get('status')})")

        show("load hypergraph-small", await client.execute_tool(
            "load_dataset", {"dataset_id": "hypergraph-small", "scope": "global"}))
        show("hypergraph info", await client.execute_tool("get_hypergraph_info", {}))
        show("top nodes by degree", await client.execute_tool(
            "compute_node_degrees", {"top_k": 5}))

        trained = await client.execute_tool(
            "train_hypergraph_model", {"model": "hgnn", "epochs": 20, "hidden": 16})
        summary = trained.get("result") or {}
        show("training result", {k: summary.get(k) for k in ("model_id", "saved", "metrics", "best_epoch")})

        model_id = summary.get("model_id")
        if model_id:
            show("inference", await client.execute_tool(
                "infer_hypergraph_model", {"model_id": model_id, "top_k": 5}))
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
