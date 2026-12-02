"""文本协议解析（text 模式）。

把模型输出的自由文本解析为结构化动作：

    <think>...</think>
    <tool_call>{"name": ..., "arguments": {...}}</tool_call>   # 可多个
    <answer>...</answer>

对齐 iGraph 的文本协议驱动思路：解析结果只描述"模型想做什么"，
真正的工具执行与循环控制交给 agent 层，保持解析器纯粹、可单测。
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
    """把单个 <tool_call> 内容解析成 0/1/多条规范化调用。"""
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
    """解析模型文本，返回 {think, tool_calls, final_answer, parse_error}。"""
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
        # 未使用协议标签：把整段文本当作答案（宽松降级）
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
    """把工具结果格式化为回灌模型的可读观察文本。"""
    if isinstance(result, (dict, list)):
        text = json.dumps(result, ensure_ascii=False, default=str)
    else:
        text = str(result)
    return f"工具 {name} 的返回结果：\n{text}"
