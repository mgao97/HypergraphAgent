"""Interactive REPL for the HypergraphAgent engine —— type tools one at a time and inspect results as you go (no LLM required).

Usage:
    python scripts/engine_repl.py
    # Or specify the engine:
    HYPER_ENGINE_URL=http://127.0.0.1:21121 python scripts/engine_repl.py

Once inside:
    load_dataset {"dataset_id":"hypergraph-small"}   # tool name + JSON arguments
    get_hypergraph_info                              # run tools with no arguments by name
    compute_node_degrees {"top_k":5}
    detect_communities {"algorithm":"louvain"}
    train_hypergraph_model {"model":"hgnn","epochs":20}   # async jobs wait automatically for a terminal state

    :tools   list all available tools
    :info    hypergraph overview for the current session
    :reset   recreate a clean session
    :help    help
    :quit    exit
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyper_engine.env import load_environment  # noqa: E402
from mcp_service.client import EngineClient  # noqa: E402

HELP = """\
输入格式：<工具名> [参数JSON]        例：compute_node_degrees {"top_k":5}
内置命令：
  :tools   列出全部工具        :info    当前超图概览
  :reset   重建会话            :help    本帮助
  :quit    退出
"""


def _dump(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


async def _call_tool(client: EngineClient, name: str, args_raw: str) -> None:
    try:
        args = json.loads(args_raw) if args_raw.strip() else {}
    except json.JSONDecodeError as exc:
        print(f"[参数错误] 不是合法 JSON：{exc}")
        return
    print(f"… 调用 {name}（含异步作业会自动等待）")
    try:
        result = await client.execute_tool(name, args)
    except Exception as exc:  # noqa: BLE001
        detail = ""
        resp = getattr(exc, "response", None)
        if resp is not None:
            detail = f"（HTTP {resp.status_code}）{resp.text[:200]}"
        print(f"[调用失败] {exc} {detail}")
        return
    _dump(result)


async def repl() -> int:
    load_environment()
    base_url = os.getenv("HYPER_ENGINE_URL", "http://127.0.0.1:21121")
    user_id = os.getenv("HYPER_AGENT_USER_ID", "repl")
    session_id = f"repl-{uuid.uuid4().hex[:8]}"

    client = EngineClient(base_url, user_id=user_id, session_id=session_id)
    try:
        try:
            health = await client.health()
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 无法连接引擎 {base_url}：{exc}")
            print("请先启动：python -m hyper_engine api")
            return 1

        await client.ensure_session()
        print(f"已连接 {base_url}  状态={health.get('status')}  会话={session_id}")
        print("输入 :help 看用法，:tools 看工具，:quit 退出。\n")

        while True:
            try:
                line = (await asyncio.to_thread(input, "engine> ")).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue

            if line in (":q", ":quit", ":exit"):
                break
            if line == ":help":
                print(HELP)
                continue
            if line == ":tools":
                try:
                    data = await client.list_tools()
                except Exception as exc:  # noqa: BLE001
                    print(f"[失败] {exc}")
                    continue
                tools = data.get("tools") or []
                for t in tools:
                    if isinstance(t, dict):
                        desc = (t.get("description") or "").strip().splitlines()
                        print(f"  {t.get('name', '?'):<32} {desc[0] if desc else ''}")
                    else:
                        print(f"  {t}")
                print(f"共 {len(tools)} 个工具。")
                continue
            if line == ":info":
                await _call_tool(client, "get_hypergraph_info", "")
                continue
            if line == ":reset":
                await client.aclose()
                session_id = f"repl-{uuid.uuid4().hex[:8]}"
                client = EngineClient(base_url, user_id=user_id, session_id=session_id)
                await client.ensure_session()
                print(f"已切换到新会话 {session_id}")
                continue

            parts = line.split(None, 1)
            await _call_tool(client, parts[0], parts[1] if len(parts) > 1 else "")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(repl()))
