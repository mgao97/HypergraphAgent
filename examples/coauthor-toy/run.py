"""小型合著超图示例（仿 iGraph examples/multi-table-csv 的数据+README 风格，附带便捷运行脚本）。

用法：
    # 终端1：启动引擎（仓库根目录）
    python -m hyper_engine api

    # 终端2：运行本示例
    python examples/coauthor-toy/run.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "hyper_engine").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

from mcp_service.client import EngineClient  # noqa: E402


async def main() -> int:
    text = (Path(__file__).parent / "hyperedges.txt").read_text(encoding="utf-8").strip()
    base_url = os.getenv("HYPER_ENGINE_URL", "http://127.0.0.1:21121")
    client = EngineClient(base_url, user_id="coauthor-demo", session_id="coauthor-demo")
    try:
        h = await client.health()
        print(f"引擎 {base_url} 状态：{h.get('status')}")
        loaded = await client.execute_tool("load_hypergraph", {"hyperedge_text": text, "name": "coauthor-toy"})
        print("载入 coauthor-toy:",
              f"节点 {loaded.get('num_nodes')}，超边 {loaded.get('num_hyperedges')}")
        info = await client.execute_tool("get_hypergraph_info", {})
        print("\n[1] 结构概览")
        for k in ("num_nodes", "num_hyperedges", "num_incidences", "density", "node_degree_stats"):
            print(f"  {k}: {info.get(k)}")
        deg = await client.execute_tool("compute_node_degrees", {"top_k": 5})
        print("\n[2] 节点度 Top5")
        for row in deg.get("top_nodes", []):
            print(f"  {row['node_name']}: {row['degree']}")
        pr = await client.execute_tool("compute_hypergraph_pagerank", {"top_k": 5})
        print("\n[3] 超图 PageRank Top5")
        for row in pr.get("top_nodes", []):
            print(f"  {row['node_name']}: {row['score']:.6f}")
        com = await client.execute_tool("detect_communities", {"algorithm": "louvain"})
        print("\n[4] Louvain 社群")
        print(f"  社群数={com.get('num_communities')}  模块度={com.get('modularity')}")
        for i, c in enumerate(com.get("communities_preview", []), 1):
            print(f"  社群{i}（{c.get('size')} 人）: {', '.join(c.get('nodes_preview', []))}")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
