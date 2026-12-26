"""Quick start: run the HypergraphAgent end to end.

Purpose
-------
A copy-and-run entry point for people new to this project:
    1) Check whether the engine is online
    2) Load a built-in dataset and inspect the hypergraph size (nodes / hyperedges / edge-size distribution)
    3) Run one classic algorithm (node degree) and one hypergraph-native algorithm (PageRank)
    4) Ask the engine to train an HGNN node classification model

Prerequisite
------------
Start the engine first in another terminal (from the repository root):

    python -m hyper_engine api

Then run this script:

    python examples/quickstart.py

If the engine is at a different address:

    HYPER_ENGINE_URL=http://127.0.0.1:21221 python examples/quickstart.py

If the engine has authentication enabled (HYPER_ENGINE_API_KEY is non-empty), pass the same token:

    HYPER_ENGINE_API_KEY=<token> python examples/quickstart.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# Support running either directly from the repository (prefer local source)
# or after installing with pip.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "hyper_engine").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

from mcp_service.client import EngineClient  # noqa: E402


def show(title: str, payload: dict, keys: list[str] | None = None) -> None:
    print(f"\n> {title}")
    if keys:
        payload = {k: payload.get(k) for k in keys}
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str)[:1200])


async def main() -> int:
    base_url = os.getenv("HYPER_ENGINE_URL", "http://127.0.0.1:21121")
    client = EngineClient(base_url, user_id="quickstart", session_id="quickstart")

    try:
        # 1) Check whether the engine is online
        try:
            health = await client.health()
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Cannot connect to engine {base_url}: {exc}")
            print("        Start it first in another terminal: python -m hyper_engine api")
            return 1
        print(f"Engine {base_url} status: {health.get('status', 'unknown')}")

        # 2) Load a built-in dataset and inspect its size
        available = await client.execute_tool("list_builtin_datasets", {})
        show("Available built-in datasets", available, ["datasets"])

        await client.execute_tool(
            "load_dataset", {"dataset_id": "hypergraph-small", "scope": "global"}
        )
        info = await client.execute_tool("get_hypergraph_info", {})
        show(
            "Hypergraph scale",
            info,
            ["name", "num_nodes", "num_hyperedges", "num_incidences", "density"],
        )

        # 3) One classic algorithm + one hypergraph-native algorithm
        degrees = await client.execute_tool("compute_node_degrees", {"top_k": 5})
        show("Top 5 nodes by degree", degrees)

        pagerank = await client.execute_tool("compute_hypergraph_pagerank", {"top_k": 5})
        show("Hypergraph PageRank Top 5", pagerank)

        # 4) Final end-to-end step: train an HGNN through the engine
        # (EngineClient automatically polls the async job until it reaches a terminal state)
        print("\n> Training a hypergraph neural network (hgnn, 20 epochs)...")
        trained = await client.execute_tool(
            "train_hypergraph_model", {"model": "hgnn", "epochs": 20, "hidden": 16}
        )
        summary = trained.get("result") or {}
        show("Training result", summary, ["model_id", "saved", "metrics", "best_epoch"])

        print("\nDone: the engine is available, data can be loaded, centrality can be computed, and the HGNN has been trained.")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
