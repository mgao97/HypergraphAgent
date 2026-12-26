"""Tool bridge: exposes HyperEngine's tool catalog (SSOT) to the Agent and forwards execution.

- **Single source of truth**: the tool list comes from ``hyper_engine.tool_catalog``; this module hardcodes no tools;
- **Two exposures**: ``openai_tools()`` for native function calling,
  ``catalog_text()`` for the system prompt in text mode;
- **Pure forwarding**: execution goes only through ``EngineClient`` to the engine HTTP API, behaving exactly like MCP/direct HTTP
  (the same service logic).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from hyper_engine.tool_catalog import get_tools
from mcp_service.client import EngineClient

# Maximum length of a result fed back to the model, to keep a single tool output from overflowing the context.
_MAX_RESULT_CHARS = 8000


def _normalize_schema(schema: dict) -> dict:
    """Fill in the fields usually required by function calling (each parameter needs a type)."""
    out = dict(schema or {})
    out.setdefault("type", "object")
    props = out.get("properties") or {}
    normalized: Dict[str, dict] = {}
    for name, spec in props.items():
        item = dict(spec or {})
        item.setdefault("type", "string")
        normalized[name] = item
    out["properties"] = normalized
    out.setdefault("required", [])
    return out


def stringify_result(result: Any, *, limit: int = _MAX_RESULT_CHARS) -> str:
    if isinstance(result, (dict, list)):
        text = json.dumps(result, ensure_ascii=False, default=str)
    else:
        text = str(result)
    if len(text) > limit:
        return text[:limit] + f"\n...(结果已截断，共 {len(text)} 字符)"
    return text


class ToolBridge:
    """Holds the engine client and the user/session identity, and provides tool declarations and execution to upper layers."""

    def __init__(
        self,
        client: Optional[EngineClient] = None,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        self.client = client or EngineClient()
        self.session_id = session_id or self.client.session_id

    # ── Tool declarations ───────────────────────────────────────────

    def tool_specs(self) -> List[dict]:
        return get_tools()

    def openai_tools(self) -> List[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec.get("description", ""),
                    "parameters": _normalize_schema(spec.get("inputSchema") or {}),
                },
            }
            for spec in get_tools()
        ]

    def catalog_text(self) -> str:
        """Compact tool catalog for text mode."""
        lines: List[str] = []
        for spec in get_tools():
            schema = spec.get("inputSchema") or {}
            required = set(schema.get("required") or [])
            params = []
            for pname, pspec in (schema.get("properties") or {}).items():
                mark = "" if pname in required else "?"
                ptype = (pspec or {}).get("type", "any")
                params.append(f"{pname}{mark}:{ptype}")
            signature = ", ".join(params)
            lines.append(f"- {spec['name']}({signature})：{spec.get('description', '')}")
        return "\n".join(lines)

    # ── Execution ───────────────────────────────────────────────────

    async def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke an engine tool; asynchronous jobs are automatically polled to a terminal state by EngineClient."""
        try:
            result = await self.client.execute_tool(
                name, arguments or {}, session_id=self.session_id
            )
        except Exception as exc:  # noqa: BLE001 - normalize any error into a structured error fed back to the model
            return {"success": False, "error": f"工具 {name} 调用失败: {exc}"}
        if not isinstance(result, dict):
            return {"success": True, "result": result}
        return result

    async def aclose(self) -> None:
        await self.client.aclose()
