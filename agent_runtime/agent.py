"""HypergraphAgent main loop.

Skeleton of one run (aligned with iGraph's "think → call tools → observe → converge" orchestration):

    user query
      └─ system + memory + query  →  model gateway
            ├─ tool calls requested → tool bridge executes → results fed back → next turn
            └─ no tool calls → final answer, done

Supports two tool modes (selected by configuration):
- native: tools are supplied via function calling, and the model returns structured tool_calls;
- text  : the tool catalog and <tool_call> protocol are written into the system prompt and extracted by the text parser.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from agent_runtime.config import AgentRuntimeConfig
from agent_runtime.instructions import build_system_prompt
from agent_runtime.memory import ConversationMemory
from agent_runtime.model_gateway import ModelGateway
from agent_runtime.protocol import format_observation, parse_model_output
from agent_runtime.tool_bridge import ToolBridge, stringify_result

EventHook = Callable[[Dict[str, Any]], None]


def _emit(hook: Optional[EventHook], **event: Any) -> None:
    if hook is not None:
        try:
            hook(event)
        except Exception:  # noqa: BLE001 - event callbacks must not affect the main loop
            pass


class HypergraphAgent:
    def __init__(
        self,
        *,
        config: AgentRuntimeConfig,
        gateway: ModelGateway,
        bridge: ToolBridge,
        memory: Optional[ConversationMemory] = None,
    ) -> None:
        self.config = config
        self.gateway = gateway
        self.bridge = bridge
        self.memory = memory or ConversationMemory(
            path=config.memory_root / f"{config.user_id}__{config.session_id}.json"
        )

    # ── Public entry points ─────────────────────────────────────────

    async def run(self, query: str, *, on_event: Optional[EventHook] = None) -> Dict[str, Any]:
        query = str(query or "").strip()
        if not query:
            return self._result("", stop_reason="empty", steps=0, tool_records=[])
        if not self.gateway.configured:
            return self._result(
                "模型网关未配置：请设置 HYPER_LLM_BASE_URL / HYPER_LLM_MODEL（及可选 API Key）。",
                stop_reason="error",
                steps=0,
                tool_records=[],
            )

        system_prompt = build_system_prompt(
            native_tools=self.config.native_tools,
            tool_catalog="" if self.config.native_tools else self.bridge.catalog_text(),
        )
        messages: List[dict] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.memory.messages())
        messages.append({"role": "user", "content": query})
        self.memory.add("user", query)

        tool_records: List[dict] = []
        try:
            if self.config.native_tools:
                return await self._run_native(messages, tool_records, on_event)
            return await self._run_text(messages, tool_records, on_event)
        except Exception as exc:  # noqa: BLE001 - normalize any error into a structured error
            _emit(on_event, kind="error", message=str(exc))
            return self._result(
                f"运行失败：{exc}", stop_reason="error", steps=len(tool_records), tool_records=tool_records
            )
        finally:
            self.memory.save()

    async def aclose(self) -> None:
        await self.bridge.aclose()
        await self.gateway.aclose()

    # ── native function calling ─────────────────────────────────────

    async def _run_native(
        self, messages: List[dict], tool_records: List[dict], on_event: Optional[EventHook]
    ) -> Dict[str, Any]:
        tools = self.bridge.openai_tools()
        for step in range(1, self.config.max_steps + 1):
            _emit(on_event, kind="step", step=step)
            reply = await self.gateway.complete(messages, tools=tools)

            if not reply.tool_calls:
                content = reply.content or ""
                messages.append({"role": "assistant", "content": content})
                self.memory.add("assistant", content)
                _emit(on_event, kind="answer", content=content)
                return self._result(content, stop_reason="answer", steps=step, tool_records=tool_records)

            assistant_msg = {
                "role": "assistant",
                "content": reply.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in reply.tool_calls
                ],
            }
            messages.append(assistant_msg)
            self.memory.add("assistant", reply.content or "", tool_calls=assistant_msg["tool_calls"])

            for tc in reply.tool_calls:
                _emit(on_event, kind="tool_call", name=tc.name, arguments=tc.arguments)
                result = await self.bridge.execute(tc.name, tc.arguments)
                content = stringify_result(result)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
                self.memory.add("tool", content, tool_call_id=tc.id)
                ok = not (isinstance(result, dict) and result.get("success") is False)
                tool_records.append({"name": tc.name, "arguments": tc.arguments, "result": result})
                _emit(on_event, kind="tool_result", name=tc.name, ok=ok)

        last = messages[-1].get("content", "") if messages else ""
        _emit(on_event, kind="max_steps", step=self.config.max_steps)
        return self._result(last, stop_reason="max_steps", steps=self.config.max_steps, tool_records=tool_records)

    # ── text protocol ───────────────────────────────────────────────

    async def _run_text(
        self, messages: List[dict], tool_records: List[dict], on_event: Optional[EventHook]
    ) -> Dict[str, Any]:
        for step in range(1, self.config.max_steps + 1):
            _emit(on_event, kind="step", step=step)
            reply = await self.gateway.complete(messages)
            parsed = parse_model_output(reply.content)

            if parsed.get("tool_calls"):
                messages.append({"role": "assistant", "content": reply.content or ""})
                self.memory.add("assistant", reply.content or "")
                observations: List[str] = []
                for call in parsed["tool_calls"]:
                    name = call["name"]
                    arguments = call.get("arguments") or {}
                    _emit(on_event, kind="tool_call", name=name, arguments=arguments)
                    result = await self.bridge.execute(name, arguments)
                    observations.append(format_observation(name, result))
                    ok = not (isinstance(result, dict) and result.get("success") is False)
                    tool_records.append({"name": name, "arguments": arguments, "result": result})
                    _emit(on_event, kind="tool_result", name=name, ok=ok)
                content = "\n\n".join(observations)
                messages.append({"role": "user", "content": content})
                self.memory.add("user", content)
                continue

            answer = parsed.get("final_answer") or parsed.get("parse_error") or ""
            messages.append({"role": "assistant", "content": answer})
            self.memory.add("assistant", answer)
            _emit(on_event, kind="answer", content=answer)
            return self._result(answer, stop_reason="answer", steps=step, tool_records=tool_records)

        _emit(on_event, kind="max_steps", step=self.config.max_steps)
        return self._result(
            "达到最大步数仍未收敛，请缩小问题范围或提高 HYPER_AGENT_MAX_STEPS。",
            stop_reason="max_steps",
            steps=self.config.max_steps,
            tool_records=tool_records,
        )

    # ── Result shaping ──────────────────────────────────────────────

    @staticmethod
    def _result(
        answer: str, *, stop_reason: str, steps: int, tool_records: List[dict]
    ) -> Dict[str, Any]:
        return {
            "answer": answer,
            "stop_reason": stop_reason,
            "steps": steps,
            "tool_calls": tool_records,
        }
