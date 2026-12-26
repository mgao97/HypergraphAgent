"""Tool bridge: dynamically register the engine's tool catalog as MCP tools and forward calls.

Key points (aligned with iGraph's dynamic MCP registration):
- **Single source of truth**: the tool list comes from ``hyper_engine.tool_catalog``; no tools are hardcoded here;
- **Real parameter names**: use ``inspect.Signature`` to generate, for each tool, a
  handler with the real parameter names and defaults, while keeping the JSON Schema constraints from the catalog as the MCP tool declaration;
- **Pure forwarding**: handlers only pass the arguments to ``EngineClient`` and contain no business logic.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

import mcp.types as types

from hyper_engine import __version__
from hyper_engine.tool_catalog import get_tools
from mcp_service.client import EngineClient, dumps

# JSON Schema primitive types -> Python annotations (used to build the Signature)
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
    """Generate an async handler with real parameter names for a tool spec.

    Usage: ``await handler(**arguments)``; omitted optional parameters fall back to their defaults.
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
    # Allow callers to pass through arbitrary advanced parameters without renaming them
    parameters.append(
        inspect.Parameter("_extra", inspect.Parameter.VAR_KEYWORD)
    )

    async def _handler(**kwargs: Any) -> dict:
        extra = kwargs.pop("_extra", {}) or {}
        arguments = {**kwargs, **extra}
        # Drop None values (to match the catalog's default semantics)
        arguments = {k: v for k, v in arguments.items() if v is not None}
        return await client.execute_tool(tool_name, arguments, session_id=session_id)

    _handler.__name__ = tool_name
    _handler.__doc__ = spec.get("description", "")
    _handler.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    return _handler


class HyperMCPBridge:
    """Holds the tool registry and engine client for the MCP server's list/call callbacks."""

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

    # ── For use by the MCP server ───────────────────────────────────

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
        except TypeError as exc:  # argument signature mismatch
            return {"success": False, "error": f"参数错误: {exc}"}
        except Exception as exc:  # noqa: BLE001 - normalize any error into a structured error
            return {"success": False, "error": f"{name} 调用失败: {exc}"}

    async def aclose(self) -> None:
        await self.client.aclose()


def build_mcp_server(bridge: Optional[HyperMCPBridge] = None, *, name: str = "hyperagent"):
    """Build the low-level MCP Server and register the list/call callbacks."""
    from mcp.server.lowlevel import Server

    br = bridge or HyperMCPBridge()

    async def _on_list_tools(ctx, params):  # noqa: ANN001 - injected by the MCP framework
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
    server.bridge = br  # type: ignore[attr-defined] - for easy testing/closing
    return server
