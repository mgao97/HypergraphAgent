"""End-to-end HypergraphAgent demo (no LLM required).

Demonstrates the engine's full capability loop in order:
    load a built-in dataset -> structure overview -> node degrees / communities / PageRank -> train HGNN -> inference

Usage:
    # Start the engine in one terminal first
    python -m hyper_engine api

    # Then run this demo
    python scripts/demo_hyperagent.py
    # Or specify the engine URL:
    HYPER_ENGINE_URL=http://127.0.0.1:21132 python scripts/demo_hyperagent.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp_service.client import EngineClient  # noqa: E402


def _title(text: str) -> None:
    print("\n" + "=" * 66)
    print(text)
    print("=" * 66)


def _show(label: str, payload: dict, keys: list[str] | None = None) -> None:
    print(f"\n▸ {label}")
    if keys:
        payload = {k: payload.get(k) for k in keys}
    import json

    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


async def _call(client, name: str, arguments: dict | None = None) -> dict:
    """Call an engine tool; provide a clear message on HTTP errors instead of raising a bare traceback."""
    import httpx

    try:
        return await client.execute_tool(name, arguments or {})
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            detail = exc.response.text[:300]
        except Exception:  # noqa: BLE001
            pass
        status = exc.response.status_code
        print(f"\n[错误] 工具 {name} 返回 HTTP {status}：{detail}")
        if status == 401:
            print(
                "提示：目标引擎已启用鉴权，请设置与服务器一致的令牌后重试：\n"
                "       export HYPER_ENGINE_API_KEY=<token>"
            )
        else:
            print(
                "提示：目标引擎可能是旧版本或未正确启动，请用当前代码重启引擎：\n"
                "       python -m hyper_engine api"
            )
        raise SystemExit(1)


async def main() -> int:
    base_url = os.getenv("HYPER_ENGINE_URL", "http://127.0.0.1:21121")
    client = EngineClient(base_url, user_id="demo", session_id="demo-session")
    try:
        try:
            health = await client.health()
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 无法连接引擎 {base_url}：{exc}")
            print("请先在另一个终端运行：python -m hyper_engine api")
            return 1

        _title("HypergraphAgent 端到端演示")
        print(f"引擎: {base_url}  状态: {health.get('status')}")

        # 1. Built-in datasets
        builtin = await _call(client, "list_builtin_datasets", {})
        _show("内置数据集", builtin, ["datasets"])

        # 2. Load a dataset
        loaded = await _call(
            client, "load_dataset", {"dataset_id": "hypergraph-small", "scope": "global"}
        )
        _show("加载 hypergraph-small", loaded)

        # 3. Structure overview
        info = await _call(client, "get_hypergraph_info", {})
        _show("超图结构概览", info)

        # 4. Classic algorithms
        _show("节点度分布（前 5）", await _call(client, "compute_node_degrees", {"top_k": 5}))
        _show("社群检测", await _call(client, "detect_communities", {"algorithm": "louvain"}))
        _show(
            "超图原生 PageRank（前 5）",
            await _call(client, "compute_hypergraph_pagerank", {"top_k": 5}),
        )

        # 5. Train HGNN (async job; the client polls automatically until it reaches a terminal state)
        print("\n▸ 训练超图神经网络（hgnn，20 epochs）… 请稍候")
        trained = await _call(
            client, "train_hypergraph_model", {"model": "hgnn", "epochs": 20, "hidden": 16}
        )
        summary = trained.get("result") or {}
        _show("训练结果", summary, ["model_id", "saved", "metrics", "best_epoch"])
        model_id = summary.get("model_id")
        if not model_id:
            print("[警告] 未拿到 model_id，跳过推理。")
            return 0

        # 6. Inference
        _show(
            "推理（前 5 预测）",
            await _call(client, "infer_hypergraph_model", {"model_id": model_id, "top_k": 5}),
        )

        # 7. Model artifact management
        _show("已保存模型", await _call(client, "list_models", {}))

        _title("演示完成")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
