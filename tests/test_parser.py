"""解析器测试：原生 tool_calls / 回退解析 / 思考提取 / 损坏 JSON。"""

from __future__ import annotations

import json

from miniagent.parser import parse

from conftest import MockResponse, MockToolCall


def test_native_tool_calls():
    resp = MockResponse(
        content="我来计算",
        tool_calls=[MockToolCall("calculator", {"expr": "1+1"}, id="call_abc")],
    )
    msg = parse(resp)
    assert not msg.is_final
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].name == "calculator"
    assert msg.tool_calls[0].id == "call_abc"
    assert json.loads(msg.tool_calls[0].arguments_json) == {"expr": "1+1"}


def test_fenced_json_fallback():
    resp = MockResponse(content='好的，我来计算：\n```json\n{"name": "calculator", "arguments": {"expr": "2*3"}}\n```')
    msg = parse(resp)
    assert not msg.is_final
    assert msg.tool_calls[0].name == "calculator"
    assert json.loads(msg.tool_calls[0].arguments_json) == {"expr": "2*3"}


def test_tag_fallback():
    resp = MockResponse(content='<tool_call>{"name": "search", "arguments": {"query": "python"}}</tool_call>')
    msg = parse(resp)
    assert not msg.is_final
    assert msg.tool_calls[0].name == "search"


def test_thinking_extraction():
    resp = MockResponse(content="[思考]先计算再回答[/思考]结果是 42")
    msg = parse(resp)
    assert msg.thinking == "先计算再回答"
    assert msg.is_final
    assert "42" in msg.content


def test_thinking_english_marker():
    resp = MockResponse(content="[thinking]step1[/thinking]答案")
    msg = parse(resp)
    assert msg.thinking == "step1"


def test_plain_text():
    resp = MockResponse(content="你好，我是助手")
    msg = parse(resp)
    assert msg.is_final
    assert msg.content == "你好，我是助手"
    assert msg.thinking is None
    assert not msg.tool_calls


def test_damaged_json_returns_error():
    resp = MockResponse(content='```json\n{"name": "calculator", "arguments": {"expr": }\n```')
    msg = parse(resp)
    assert msg.error is not None
    assert "解析失败" in msg.error