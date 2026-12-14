"""工具桥：把引擎 tool catalog 动态注册为 MCP 工具并转发调用。

要点（对齐 iGraph 的 MCP 动态注册）：
- **单一真相源**：工具清单来自 ``hyper_engine.tool_catalog``，此处不硬编码任何工具；
- **真实参数名**：用 ``inspect.Signature`` 为每个工具生成带真实参数名与默认值的
  handler，同时保留 catalog 里的 JSON Schema 约束作为 MCP 工具声明；
- **纯转发**：handler 只负责把实参交给 ``EngineClient``，不含任何业务逻辑。
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

import mcp.types as types

from hyper_engine import __version__
from hyper_engine.tool_catalog import get_tools
from mcp_service.client import EngineClient, dumps

# JSON Schema 基础类型 -> Python 注解（用于生成 Signature）
_JSON_TO_PY: Dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "object": dict,
    "array": list,
}


@dataclass
class RegisteredTool:
    name: str
    description: str
    input_schema: dict
    category: str
    param_names: List[str]
    handler: Callable[..., Awaitable[dict]]


def _annotation(schema: dict) -> type:
    return _JSON_TO_PY.get(schema.get("type", "string"), str)


def build_dynamic_handler(
    spec: dict,
    client: EngineClient,
    *,
    session_id: Optional[str] = None,
) -> Callable[..., Awaitable[dict]]:
    """为一条工具规格生成带真实参数名的异步 handler。

    调用方式：``await handler(**arguments)``，未提供的可选参数落到默认值。
    """
    schema = spec.get("inputSchema") or {}
    properties: Dict[str, dict] = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    tool_name = spec["name"]

    parameters: List[inspect.Parameter] = []
    for pname, pschema in properties.items():
        if pname in required:
            default = inspect.Parameter.empty
        else:
            default = pschema.get("default", None)
        parameters.append(
            inspect.Parameter(
                pname,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=default,
                annotation=_annotation(pschema),
            )
        )
    # 允许调用方透传任意进阶参数而无需改名
    parameters.append(
        inspect.Parameter("_extra", inspect.Parameter.VAR_KEYWORD)
    )

    async def _handler(**kwargs: Any) -> dict:
        extra = kwargs.pop("_extra", {}) or {}
        arguments = {**kwargs, **extra}
        # 丢弃 None 值（保持与 catalog 默认语义一致）
        arguments = {k: v for k, v in arguments.items() if v is not None}
        return await client.execute_tool(tool_name, arguments, session_id=session_id)

    _handler.__name__ = tool_name
    _handler.__doc__ = spec.get("description", "")
    _handler.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    return _handler


class HyperMCPBridge:
    """持有工具注册表与引擎客户端，供 MCP server 的 list/call 使用。"""

    def __init__(
        self,
        client: Optional[EngineClient] = None,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        self.client = client or EngineClient()
        self.session_id = session_id or self.client.session_id
        self.tools: Dict[str, RegisteredTool] = {}
        for spec in get_tools():
            handler = build_dynamic_handler(spec, self.client, session_id=self.session_id)
            self.tools[spec["name"]] = RegisteredTool(
                name=spec["name"],
                description=spec.get("description", ""),
                input_schema=spec.get("inputSchema") or {"type": "object", "properties": {}},
                category=spec.get("category", "general"),
                param_names=list((spec.get("inputSchema") or {}).get("properties", {}).keys()),
                handler=handler,
            )

    # ── 供 MCP server 使用 ──────────────────────────────────────────

    def list_tool_specs(self) -> List[types.Tool]:
        return [
            types.Tool(
                name=t.name,
                description=t.description,
                input_schema=t.input_schema,
            )
            for t in self.tools.values()
        ]

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> dict:
        registered = self.tools.get(name)
        if registered is None:
            return {"success": False, "error": f"未知工具: {name}"}
        try:
            return await registered.handler(**(arguments or {}))
        except TypeError as exc:  # 参数签名不匹配
            return {"success": False, "error": f"参数错误: {exc}"}
        except Exception as exc:  # noqa: BLE001 - 统一转结构化错误
            return {"success": False, "error": f"{name} 调用失败: {exc}"}

    async def aclose(self) -> None:
        await self.client.aclose()


def build_mcp_server(bridge: Optional[HyperMCPBridge] = None, *, name: str = "hyperagent"):
    """构造低层 MCP Server，注册 list/call 回调。"""
    from mcp.server.lowlevel import Server

    br = bridge or HyperMCPBridge()

    async def _on_list_tools(ctx, params):  # noqa: ANN001 - 由 MCP 框架注入
        return types.ListToolsResult(tools=br.list_tool_specs())

    async def _on_call_tool(ctx, params):  # noqa: ANN001
        arguments = dict(getattr(params, "arguments", None) or {})
        result = await br.call_tool(params.name, arguments)
        is_error = isinstance(result, dict) and result.get("success") is False
        structured = result if isinstance(result, dict) else None
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=dumps(result))],
            structured_content=structured,
            is_error=is_error,
        )

    server = Server(
        name,
        version=__version__,
        instructions=(
            "HypergraphAgent 超图数据智能体引擎。提供超图加载、经典算法分析、"
            "超图神经网络训练与推理等工具。首次使用先调用 load_hypergraph 或 load_dataset。"
        ),
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
    )
    server.bridge = br  # type: ignore[attr-defined] - 便于测试/关闭
    return server
