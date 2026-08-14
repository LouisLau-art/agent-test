"""LLM 输出解析：AssistantMessage 数据类 + 解析逻辑。

- 主路径：解析 OpenAI 原生 tool_calls 字段（结构化，qwen 等模型直接支持）；
- 回退路径：识别文本中的 ```json fenced code block 或 <tool_call>...</tool_call>
  标签，内容为 {"name": ..., "arguments": {...}} 则视为工具调用；
- 思考提取：content 含 [思考]...[/思考] 或 [thinking]...[/thinking] 时提取为
  thinking（不进用户视野但保留在历史中）；无标记则 content 整体即答案；
- 解析失败（JSON 损坏等）不抛异常，返回带 error 标记的结果，由 runtime 补救。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# 思考标记
_THINKING_RE = re.compile(r"\[(?:思考|thinking)\](.*?)\[/(?:思考|thinking)\]", re.S)
# 回退路径：fenced json 代码块 / <tool_call> 标签
_FENCED_JSON_RE = re.compile(r"```json\s*(.*?)\s*```", re.S)
_TAG_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


@dataclass
class ToolCall:
    """一次工具调用。arguments_json 为 JSON 字符串（OpenAI 格式）。"""

    name: str
    arguments_json: str
    id: str = ""  # tool_call_id，用于 tool 消息回灌


@dataclass
class AssistantMessage:
    """解析后的助手消息。

    content 为完整原始文本（含思考标记，保留在历史中）；
    thinking 为提取出的思考过程（展示层使用）；
    tool_calls 非空表示需要执行工具；is_final 表示是否为最终答案；
    error 非空表示解析失败。
    """

    content: str
    thinking: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    is_final: bool = True
    error: str | None = None


def parse(resp: Any) -> AssistantMessage:
    """解析 LLM 响应（OpenAI 格式）为 AssistantMessage。"""
    message = resp.choices[0].message
    content = message.content or ""
    thinking = _extract_thinking(content)

    # 主路径：原生 tool_calls
    native_calls = getattr(message, "tool_calls", None) or []
    if native_calls:
        calls: list[ToolCall] = []
        for tc in native_calls:
            fn = tc.function
            calls.append(
                ToolCall(
                    name=fn.name,
                    arguments_json=fn.arguments or "{}",
                    id=getattr(tc, "id", ""),
                )
            )
        return AssistantMessage(content=content, thinking=thinking, tool_calls=calls, is_final=False)

    # 回退路径：文本中的 fenced json / <tool_call> 标签
    calls, err = _parse_fallback(content)
    if err:
        return AssistantMessage(content=content, thinking=thinking, is_final=True, error=err)
    if calls:
        return AssistantMessage(content=content, thinking=thinking, tool_calls=calls, is_final=False)

    # 纯文本答案
    return AssistantMessage(content=content, thinking=thinking, is_final=True)


def _extract_thinking(content: str) -> str | None:
    """提取 [思考]/[thinking] 标记内的内容。"""
    m = _THINKING_RE.search(content)
    if m:
        return m.group(1).strip()
    return None


def _parse_fallback(content: str) -> tuple[list[ToolCall] | None, str | None]:
    """解析文本中的工具调用意图。返回 (calls, error)，二者至多一个非空。"""
    blocks = _FENCED_JSON_RE.findall(content) + _TAG_CALL_RE.findall(content)
    if not blocks:
        return None, None
    calls: list[ToolCall] = []
    for block in blocks:
        try:
            data = json.loads(block.strip())
        except json.JSONDecodeError:
            return None, "工具调用 JSON 解析失败"
        if not isinstance(data, dict) or "name" not in data:
            continue
        args = data.get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        calls.append(
            ToolCall(
                name=str(data["name"]),
                arguments_json=json.dumps(args, ensure_ascii=False),
                id=f"call_fallback_{len(calls)}",
            )
        )
    if calls:
        return calls, None
    return None, None