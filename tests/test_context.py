"""上下文管理测试：压缩触发 / 最近轮保留 / 摘要最前 / 降级截断 / 超长结果截断。"""

from __future__ import annotations

from miniagent.context import ContextManager

from conftest import MockLLM, MockResponse, assistant_msg, make_config


def _add_turn(ctx, text, resp_text="好的"):
    ctx.add_user(text)
    ctx.add_assistant(assistant_msg(resp_text))


def test_compress_by_turns_keeps_recent(tmp_path):
    """轮次超限触发压缩，最近 1 轮保留，摘要消息在最前。"""
    config = make_config(tmp_path, context_max_turns=2, context_keep_recent_turns=1)
    llm = MockLLM(responses=[MockResponse(content="历史已摘要：用户想记待办X")])
    ctx = ContextManager("s1", llm, config)
    _add_turn(ctx, "第一轮")
    _add_turn(ctx, "第二轮")
    _add_turn(ctx, "第三轮")  # 3 > 2 → 触发压缩

    assert ctx.should_compress()
    info = ctx.compress()
    assert info["mode"] == "summary"

    # 摘要消息在最前
    assert ctx.messages[0]["role"] == "system"
    assert ctx.messages[0]["content"].startswith("[摘要]")
    assert "待办X" in ctx.messages[0]["content"]
    # 最近 1 轮保留（user + assistant）
    assert ctx.messages[-2]["content"] == "第三轮"
    assert ctx.messages[-1]["role"] == "assistant"
    # 旧消息被移除
    assert all(m.get("content") != "第一轮" for m in ctx.messages)


def test_compress_by_tokens(tmp_path):
    """估算 token 超限触发压缩。"""
    config = make_config(tmp_path, context_max_tokens=100, context_keep_recent_turns=1)
    llm = MockLLM(responses=[MockResponse(content="摘要")])
    ctx = ContextManager("s1", llm, config)
    _add_turn(ctx, "x" * 300)  # 300 字符 ≈ 100 token
    _add_turn(ctx, "y" * 300)
    assert ctx.should_compress()
    ctx.compress()
    assert ctx.messages[0]["content"].startswith("[摘要]")


def test_compress_fallback_truncate(tmp_path):
    """摘要生成失败 → 降级为截断，保留说明消息与最近轮。"""
    config = make_config(tmp_path, context_max_turns=2, context_keep_recent_turns=1)
    llm = MockLLM(fail=True)  # 摘要调用抛错
    ctx = ContextManager("s1", llm, config)
    _add_turn(ctx, "第一轮")
    _add_turn(ctx, "第二轮")
    _add_turn(ctx, "第三轮")
    info = ctx.compress()
    assert info["mode"] == "truncate"
    assert ctx.messages[0]["role"] == "system"
    assert "截断" in ctx.messages[0]["content"]
    assert any(m.get("content") == "第三轮" for m in ctx.messages)


def test_long_tool_result_truncated(tmp_path):
    """单条工具结果超过 2000 字符被截断并附注。"""
    config = make_config(tmp_path)
    llm = MockLLM()
    ctx = ContextManager("s1", llm, config)
    ctx.add_tool_result("call_1", "x" * 5000)
    content = ctx.messages[-1]["content"]
    assert len(content) < 5000
    assert "已截断" in content
    assert ctx.messages[-1]["role"] == "tool"
    assert ctx.messages[-1]["tool_call_id"] == "call_1"


def test_no_compress_when_under_limits(tmp_path):
    config = make_config(tmp_path, context_max_turns=10)
    llm = MockLLM()
    ctx = ContextManager("s1", llm, config)
    _add_turn(ctx, "第一轮")
    assert not ctx.should_compress()
    assert ctx.maybe_compress() is None
    assert len(ctx.messages) == 2