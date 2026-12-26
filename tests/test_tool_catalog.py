"""Minimal regression tests for tool catalog (SSOT) consistency."""

from __future__ import annotations

from hyper_engine.service import HyperEngineService
from hyper_engine.tool_catalog import TOOLS, tools_by_category


def test_catalog_shape() -> None:
    assert len(TOOLS) == 25
    names = [tool["name"] for tool in TOOLS]
    assert len(set(names)) == len(names)
    for tool in TOOLS:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"
        assert tool["category"]


def test_categories_cover_all_tools() -> None:
    by_category = tools_by_category()
    assert sum(len(group) for group in by_category.values()) == len(TOOLS)


def test_service_exposes_same_catalog() -> None:
    result = HyperEngineService.list_tools()
    assert result["success"] is True
    assert [tool["name"] for tool in result["tools"]] == [tool["name"] for tool in TOOLS]
