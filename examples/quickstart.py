"""快速上手：端到端跑通 HypergraphAgent。

用途
----
给第一次接触本项目的人一个「照抄就能出结果」的入口：
    1) 检查引擎是否在线
    2) 载入内置数据集，看超图规模（节点 / 超边 / 超边大小分布）
    3) 跑一个经典算法（节点度）与一个超图原生算法（PageRank）
    4) 调用引擎训练一次 HGNN 节点分类模型

前置
----
先在另一个终端启动引擎（本仓库根目录执行）：

    python -m hyper_engine api

然后运行本脚本：

    python examples/quickstart.py

如果引擎在别的地址：

    HYPER_ENGINE_URL=http://127.0.0.1:21221 python examples/quickstart.py

如果引擎开了鉴权（HYPER_ENGINE_API_KEY 非空），需要带上同样的令牌：

    HYPER_ENGINE_API_KEY=<token> python examples/quickstart.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# 支持两种运行方式：仓库内直接运行（优先用本地源码），或 pip 安装后运行。
_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "hyper_engine").is_dir():
    sys.path.insert(0, str(_REPO_ROOT))

from mcp_service.client import EngineClient  # noqa: E402


def show(title: str, payload: dict, keys: list[str] | None = None) -> None:
    print(f"\n▸ {title}")
    if keys:
        payload = {k: payload.get(k) for k in keys}
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str)[:1200])


async def main() -> int:
    base_url = os.getenv("HYPER_ENGINE_URL", "http://127.0.0.1:21121")
    client = EngineClient(base_url, user_id="quickstart", session_id="quickstart")

    try:
        # 1) 引擎是否在线
        try:
            health = await client.health()
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 连不上引擎 {base_url}：{exc}")
            print("       请先在另一个终端执行：python -m hyper_engine api")
            return 1
        print(f"引擎 {base_url} 状态：{health.get('status', 'unknown')}")

        # 2) 载入内置数据集并看规模
        available = await client.execute_tool("list_builtin_datasets", {})
        show("可用的内置数据集", available, ["datasets"])

        await client.execute_tool(
            "load_dataset", {"dataset_id": "hypergraph-small", "scope": "global"}
        )
        info = await client.execute_tool("get_hypergraph_info", {})
        show(
            "超图规模",
            info,
            ["name", "num_nodes", "num_hyperedges", "num_incidences", "density"],
        )

        # 3) 一个经典算法 + 一个超图原生算法
        degrees = await client.execute_tool("compute_node_degrees", {"top_k": 5})
        show("度数最高的 5 个节点", degrees)

        pagerank = await client.execute_tool("compute_hypergraph_pagerank", {"top_k": 5})
        show("超图 PageRank 前 5", pagerank)

        # 4) 端到端最后一步：通过引擎训练一次 HGNN（异步作业由 EngineClient 自动轮询到终态）
        print("\n▸ 训练一次超图神经网络（hgnn，20 epochs）…")
        trained = await client.execute_tool(
            "train_hypergraph_model", {"model": "hgnn", "epochs": 20, "hidden": 16}
        )
        summary = trained.get("result") or {}
        show("训练结果", summary, ["model_id", "saved", "metrics", "best_epoch"])

        print("\n完成：引擎可用，数据可载入，中心性可计算，HGNN 已训练。")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
