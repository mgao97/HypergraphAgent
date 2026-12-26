"""Regression tests for the engine service's session lifecycle and tool execution."""

from __future__ import annotations

import asyncio

from hyper_engine.service import HyperEngineService


def test_session_lifecycle() -> None:
    service = HyperEngineService()
    service.ensure_session("user-1", "session-1", "demo")
    sessions = service.list_sessions("user-1")
    assert len(sessions) == 1
    assert sessions[0].session_id == "session-1"
    result = service.delete_session("user-1", "session-1")
    assert result["success"] is True
    assert service.list_sessions("user-1") == []


def test_load_hypergraph_via_tool() -> None:
    service = HyperEngineService()
    service.ensure_session("user-1", "session-1")
    result = asyncio.run(
        service.execute_tool(
            "user-1",
            "session-1",
            "load_hypergraph",
            {"hyperedge_text": "A B C\nC D", "name": "demo"},
        )
    )
    assert result.get("success") is True
    info = asyncio.run(service.execute_tool("user-1", "session-1", "get_hypergraph_info", {}))
    assert info["num_nodes"] == 4
