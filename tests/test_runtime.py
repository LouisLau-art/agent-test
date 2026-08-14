"""运行时主循环测试（关键，≥9 用例，全部用 MockLLM）。"""

from __future__ import annotations

import json

from miniagent.parser import AssistantMessage

from conftest import MockLLM, MockResponse, MockToolCall, make_runtime


def test_direct_reply_no_tools(tmp_path):
    """a. 直接回复不调工具。"""
    mock = MockLLM(responses=[MockResponse(content="你好，我是 miniagent")])
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    result = runtime.run("你好")
    assert isinstance(result, AssistantMessage)
    assert "miniagent" in result.content
    assert not result.tool_calls
    assert len(mock.calls) == 1


def test_single_tool_call(tmp_path):
    """b. 单次工具调用（calculator）→ 基于结果回答。"""
    mock = MockLLM(
        responses=[
            MockResponse(content="我来计算", tool_calls=[MockToolCall("calculator", {"expr": "123*456"}, id="c1")]),
            MockResponse(content="123*456 = 56088"),
        ]
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    result = runtime.run("帮我算 123*456")
    assert "56088" in result.content
    # 工具结果已进入上下文（tool role 消息）
    assert any(m["role"] == "tool" for m in session.context.messages)
    # 第一轮请求带了 tools 参数
    assert mock.calls[0]["tools"] is not None
    names = {t["function"]["name"] for t in mock.calls[0]["tools"]}
    assert "calculator" in names


def test_multi_step_tool_chain(tmp_path):
    """c. 多步工具链：先 search 后 calculator。"""
    mock = MockLLM(
        responses=[
            MockResponse(content="先搜索", tool_calls=[MockToolCall("search", {"query": "python"}, id="s1")]),
            MockResponse(content="再计算", tool_calls=[MockToolCall("calculator", {"expr": "2**10"}, id="c1")]),
            MockResponse(content="搜索到 python 资料，且 2**10 = 1024"),
        ]
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    result = runtime.run("搜索 python 并计算 2 的 10 次方")
    assert "1024" in result.content
    assert len(mock.calls) == 3


def test_tool_error_then_retry(tmp_path):
    """d. 工具报错 → 模型收到错误信息后改用正确参数重试成功。"""
    mock = MockLLM(
        responses=[
            MockResponse(content="调用", tool_calls=[MockToolCall("calculator", {"expr": "1/0"}, id="c1")]),
            MockResponse(content="修正参数", tool_calls=[MockToolCall("calculator", {"expr": "10/2"}, id="c2")]),
            MockResponse(content="10/2 = 5.0"),
        ]
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    result = runtime.run("计算 10/2")
    assert "5" in result.content
    # 错误信息以 tool 消息回灌（不回滚）
    tool_msgs = [m for m in session.context.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert "除零" in tool_msgs[0]["content"]
    assert "5.0" in tool_msgs[1]["content"]


def test_followup_question(tmp_path):
    """e. 追问：第一轮记 todo，第二轮纯对话追问"我刚才记了什么"。"""
    mock = MockLLM(
        responses=[
            MockResponse(content="好的", tool_calls=[MockToolCall("todo", {"action": "add", "item": "写周报"}, id="t1")]),
            MockResponse(content="已记入待办"),
            MockResponse(content="你刚才记了：写周报"),
        ]
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    runtime.run("帮我记一个待办：写周报")
    result = runtime.run("我刚才记了什么")
    assert "写周报" in result.content
    # 第二轮请求中包含第一轮完整历史
    assert "写周报" in json.dumps(mock.calls[2]["messages"], ensure_ascii=False)
    assert "已记入待办" in json.dumps(mock.calls[2]["messages"], ensure_ascii=False)


def test_tool_followup(tmp_path):
    """f. 带工具的追问：第一轮查天气，第二轮"顺便记入待办"。"""
    mock = MockLLM(
        responses=[
            MockResponse(content="查天气", tool_calls=[MockToolCall("weather", {"city": "北京"}, id="w1")]),
            MockResponse(content="北京天气晴"),
            MockResponse(content="好的", tool_calls=[MockToolCall("todo", {"action": "add", "item": "买牛奶"}, id="t1")]),
            MockResponse(content="已记入待办"),
        ]
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    runtime.run("北京天气怎么样")
    result = runtime.run("顺便把买牛奶记入待办")
    assert "已记入待办" in result.content
    assert session.todo[0]["text"] == "买牛奶"


def test_compression_then_followup(tmp_path):
    """g. 长对话触发压缩后追问仍能回答（摘要保留关键事实）。"""
    mock = MockLLM(
        responses=[
            MockResponse(content="好的"),  # 第 1 轮
            MockResponse(content="好的"),  # 第 2 轮
            MockResponse(content="历史已摘要：用户想记待办X"),  # 摘要调用
            MockResponse(content="好的"),  # 第 3 轮
            MockResponse(content="你刚才想记待办X"),  # 第 4 轮追问（基于摘要回答）
        ]
    )
    runtime, session, config = make_runtime(
        tmp_path, mock=mock, config_overrides={"context_max_turns": 2, "context_keep_recent_turns": 1}
    )
    runtime.run("我想记待办X")
    runtime.run("好的")
    runtime.run("再记一个Y")
    # 摘要消息已出现在历史最前
    assert session.context.messages[0]["role"] == "system"
    assert session.context.messages[0]["content"].startswith("[摘要]")
    result = runtime.run("我刚才记了什么")
    assert "待办X" in result.content


def test_llm_failure_friendly_error(tmp_path):
    """h. LLM 连续失败 → 返回友好错误，不崩溃。"""
    mock = MockLLM(fail=True)
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    result = runtime.run("你好")
    assert isinstance(result, str)
    assert "LLM" in result or "服务" in result


def test_tool_loop_limit(tmp_path):
    """i. 工具循环超过 MAX_TOOL_ITERATIONS → 终止并提示。"""
    mock = MockLLM(
        default=MockResponse(content="继续", tool_calls=[MockToolCall("calculator", {"expr": "1+1"}, id="loop")])
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock, config_overrides={"max_tool_iterations": 3})
    result = runtime.run("一直算")
    assert isinstance(result, str)
    assert "上限" in result
    assert len(mock.calls) == 3  # 正好调用 3 次后终止


def test_empty_input(tmp_path):
    """空输入/纯空白直接提示，不调用 LLM。"""
    mock = MockLLM()
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    for bad in ["", "   ", "\t\n"]:
        result = runtime.run(bad)
        assert isinstance(result, str)
        assert "输入为空" in result
    assert len(mock.calls) == 0


def test_parse_failure_retry_once(tmp_path):
    """解析失败 → 提示模型重新输出并重试一次。"""
    mock = MockLLM(
        responses=[
            MockResponse(content='```json\n{"name": "calculator", "arguments": {"expr": }\n```'),  # 损坏 JSON
            MockResponse(content="结果：1+1=2"),
        ]
    )
    runtime, session, config = make_runtime(tmp_path, mock=mock)
    result = runtime.run("1+1 等于几")
    assert isinstance(result, AssistantMessage)
    assert "2" in result.content
    assert len(mock.calls) == 2