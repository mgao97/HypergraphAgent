"""Model gateway: a minimal wrapper around the OpenAI-compatible Chat Completions API.

Single responsibility—send the normalized messages (+ optional tools) and normalize the response into
``ModelReply`` (content + normalized tool_calls). No business or tool logic is mixed in,
making it easy to substitute a fake gateway for unit tests when no real provider is available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)


def _parse_arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class ModelGateway:
    """OpenAI-compatible gateway. The client is created lazily, with a clear error when credentials are missing."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str = "",
        base_url: str = "",
        temperature: float = 0.2,
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.timeout = timeout
        self._client = None

    # ── Lifecycle ───────────────────────────────────────────────────

    def _get_client(self):
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "未安装 openai SDK，请执行 `pip install openai` 后再使用 Agent。"
                ) from exc
            kwargs: Dict[str, Any] = {"api_key": self.api_key or "sk-local", "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    @property
    def configured(self) -> bool:
        """Whether usable configuration is present (at least a model and endpoint URL are specified)."""
        return bool(self.model and self.base_url)

    # ── Invocation ──────────────────────────────────────────────────

    async def complete(
        self,
        messages: List[dict],
        *,
        tools: Optional[List[dict]] = None,
    ) -> ModelReply:
        client = self._get_client()
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = await client.chat.completions.create(**payload)
        message = response.choices[0].message

        calls: List[ToolCall] = []
        for tc in getattr(message, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            calls.append(
                ToolCall(
                    id=str(getattr(tc, "id", "") or f"call_{len(calls)}"),
                    name=str(getattr(fn, "name", "") or ""),
                    arguments=_parse_arguments(getattr(fn, "arguments", None)),
                )
            )
        return ModelReply(content=message.content or "", tool_calls=calls)
