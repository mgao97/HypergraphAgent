"""Agent Runtime command-line entry point.

Usage:
    python -m agent_runtime                       # interactive chat
    python -m agent_runtime "Show the node degree distribution of the current hypergraph"
    python -m agent_runtime --session demo "Load the dataset hypergraph-small"
    python -m agent_runtime --mode text "..."     # models without function calling

See .env.example for optional environment variables (HYPER_LLM_* / HYPER_ENGINE_URL / HYPER_AGENT_*).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional

from agent_runtime.config import AgentRuntimeConfig
from agent_runtime.runner import create_agent


def _print_event(event: dict) -> None:
    kind = event.get("kind")
    if kind == "step":
        print(f"\n[step {event['step']}]", file=sys.stderr)
    elif kind == "tool_call":
        print(f"  → 调用 {event['name']} {event.get('arguments')}", file=sys.stderr)
    elif kind == "tool_result":
        mark = "ok" if event.get("ok") else "err"
        print(f"  ← {event['name']} [{mark}]", file=sys.stderr)
    elif kind == "max_steps":
        print(f"  ! 达到最大步数 {event['step']}", file=sys.stderr)
    elif kind == "error":
        print(f"  ! 错误: {event['message']}", file=sys.stderr)


def _build_config(args: argparse.Namespace) -> AgentRuntimeConfig:
    cfg = AgentRuntimeConfig.from_env()
    overrides = {}
    if args.session:
        overrides["session_id"] = args.session
    if args.user:
        overrides["user_id"] = args.user
    if args.mode:
        overrides["tool_mode"] = args.mode
    if args.max_steps:
        overrides["max_steps"] = args.max_steps
    if not overrides:
        return cfg
    from dataclasses import replace

    return replace(cfg, **overrides)


async def _run_once(query: str, cfg: AgentRuntimeConfig) -> int:
    agent = create_agent(cfg)
    try:
        result = await agent.run(query, on_event=_print_event)
    finally:
        await agent.aclose()
    print("\n" + (result.get("answer") or "").strip())
    return 0 if result.get("stop_reason") != "error" else 1


async def _repl(cfg: AgentRuntimeConfig) -> int:
    agent = create_agent(cfg)
    print(
        f"HypergraphAgent 就绪（user={cfg.user_id} session={cfg.session_id} mode={cfg.tool_mode}）。"
        "输入问题开始，`:reset` 清空记忆，`:quit` 退出。"
    )
    try:
        while True:
            try:
                query = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not query:
                continue
            if query in {":quit", ":exit"}:
                break
            if query == ":reset":
                agent.memory.reset()
                print("已清空会话记忆。")
                continue
            result = await agent.run(query, on_event=_print_event)
            print("\n" + (result.get("answer") or "").strip())
    finally:
        await agent.aclose()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    # Load .env before building AgentRuntimeConfig; otherwise a fresh CLI
    # process only sees variables that were already exported in the shell.
    from hyper_engine.env import load_environment

    load_environment()
    parser = argparse.ArgumentParser(prog="agent_runtime", description="HypergraphAgent 超图数据智能体")
    parser.add_argument("query", nargs="*", help="一次性问答；缺省进入交互模式")
    parser.add_argument("--session", help="会话标识（覆盖 HYPER_AGENT_SESSION_ID）")
    parser.add_argument("--user", help="用户标识（覆盖 HYPER_AGENT_USER_ID）")
    parser.add_argument("--mode", choices=["native", "text"], help="工具模式")
    parser.add_argument("--max-steps", type=int, dest="max_steps", help="最大步数")
    args = parser.parse_args(argv)

    cfg = _build_config(args)
    query = " ".join(args.query).strip()
    if query:
        return asyncio.run(_run_once(query, cfg))
    return asyncio.run(_repl(cfg))


if __name__ == "__main__":
    raise SystemExit(main())
