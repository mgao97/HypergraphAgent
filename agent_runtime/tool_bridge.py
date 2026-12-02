"""工具桥：把 HyperEngine 的 tool catalog（SSOT）暴露给 Agent，并转发执行。

- **单一真相源**：工具清单来自 ``hyper_engine.tool_catalog``，本模块不硬编码任何工具；
- **两种暴露**：``openai_tools()`` 供 native function calling，
  ``catalog_text()`` 供 text 模式的系统提示词；
- **纯转发**：执行只经 ``EngineClient`` 打到引擎 HTTP API，与 MCP/直连 HTTP
  行为完全一致（同一套 service 逻辑）。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from hyper_engine.tool_catalog import get_tools
from mcp_service.client import EngineClient

# 回灌给模型的结果长度上限，避免单条工具输出撑爆上下文。
_MAX_RESULT_CHARS = 8000


def _normalize_schema(schema: dict) -> dict:
    """补齐 function calling 通常要求的字段（每个参数需有 type）。"""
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
    """持有引擎客户端与人/会话身份，向上提供工具声明与执行。"""

    def __init__(
        self,
        client: Optional[EngineClient] = None,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        self.client = client or EngineClient()
        self.session_id = session_id or self.client.session_id

    # ── 工具声明 ────────────────────────────────────────────────────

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
        """面向 text 模式的紧凑工具目录。"""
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

    # ── 执行 ────────────────────────────────────────────────────────

    async def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """调用引擎工具；异步作业由 EngineClient 自动轮询到终态。"""
        try:
            result = await self.client.execute_tool(
                name, arguments or {}, session_id=self.session_id
            )
        except Exception as exc:  # noqa: BLE001 - 统一转结构化错误回灌给模型
            return {"success": False, "error": f"工具 {name} 调用失败: {exc}"}
        if not isinstance(result, dict):
            return {"success": True, "result": result}
        return result

    async def aclose(self) -> None:
        await self.client.aclose()
