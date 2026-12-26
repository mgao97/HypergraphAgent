"""Text protocol parsing (text mode).

Parse the free-form text emitted by the model into structured actions:

    <think>...</think>
    <tool_call>{"name": ..., "arguments": {...}}</tool_call>   # multiple allowed
    <answer>...</answer>

Aligned with iGraph's text-protocol-driven approach: the parse result only describes "what the model wants to do";
actual tool execution and loop control are left to the agent layer, keeping the parser pure and unit-testable.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def _strip(text: str) -> str:
    return str(text or "").strip()


def _parse_tool_call_payload(payload: str) -> List[Dict[str, Any]]:
    """Parse the contents of a single <tool_call> into zero, one, or more normalized calls."""
    text = _strip(payload)
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    return _normalize_calls(data)


def _normalize_calls(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        calls: List[Dict[str, Any]] = []
        for item in data:
            calls.extend(_normalize_calls(item))
        return calls
    if not isinstance(data, dict):
        return []
    # {"tool_calls": [{"name":..., "arguments":...}, ...]}
    if isinstance(data.get("tool_calls"), list):
        return _normalize_calls(data["tool_calls"])
    name = data.get("name") or data.get("tool") or data.get("tool_name")
    if not name:
        return []
    arguments = data.get("arguments")
    if arguments is None:
        arguments = data.get("args") or data.get("parameters") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return [{"name": str(name), "arguments": arguments}]


def parse_model_output(text: str) -> Dict[str, Any]:
    """Parse model text and return {think, tool_calls, final_answer, parse_error}."""
    raw = str(text or "")
    think_match = _THINK_RE.search(raw)
    think = _strip(think_match.group(1)) if think_match else ""

    tool_calls: List[Dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(raw):
        payload = match.group(1)
        parsed = _parse_tool_call_payload(payload)
        if not parsed and _strip(payload):
            return {
                "think": think,
                "tool_calls": [],
                "final_answer": "",
                "parse_error": f"<tool_call> JSON 解析失败: {_strip(payload)[:200]}",
            }
        tool_calls.extend(parsed)

    answer_match = _ANSWER_RE.search(raw)
    final_answer = _strip(answer_match.group(1)) if answer_match else ""

    parse_error = ""
    if not tool_calls and not final_answer:
        # Protocol tags not used: treat the entire text as the answer (lenient fallback)
        final_answer = _strip(raw)
        if not final_answer:
            parse_error = "模型输出为空"
    return {
        "think": think,
        "tool_calls": tool_calls,
        "final_answer": final_answer,
        "parse_error": parse_error,
    }


def format_observation(name: str, result: Any) -> str:
    """Format a tool result as readable observation text fed back to the model."""
    if isinstance(result, (dict, list)):
        text = json.dumps(result, ensure_ascii=False, default=str)
    else:
        text = str(result)
    return f"工具 {name} 的返回结果：\n{text}"
