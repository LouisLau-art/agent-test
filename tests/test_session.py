"""会话管理测试：独立隔离 / 切换继续 / 持久化 round-trip。"""

from __future__ import annotations

import os

from miniagent.builtin_tools import set_current_session, todo
from miniagent.session import SessionManager

from conftest import MockLLM, assistant_msg, make_config


def test_two_sessions_isolated(tmp_path):
    """用户 A 开两个窗口：待办与上下文完全隔离。"""
    config = make_config(tmp_path)
    llm = MockLLM()
    manager = SessionManager(config, llm)
    a = manager.create()
    b = manager.create()
    assert a.id != b.id

    # 窗口 1：查天气 + 记待办
    set_current_session(a)
    a.context.add_user("北京天气怎么样")
    a.context.add_assistant(assistant_msg("北京晴"))
    todo("add", item="窗口1的待办")

    # 窗口 2：写周报 + 记待办
    set_current_session(b)
    b.context.add_user("帮我写周报")
    b.context.add_assistant(assistant_msg("好的"))
    todo("add", item="窗口2的待办")

    # 互相不可见
    set_current_session(a)
    r = todo("list")
    assert "窗口1的待办" in r.output and "窗口2的待办" not in r.output
    assert len(a.context.messages) == 2 and len(b.context.messages) == 2
    assert a.context.messages[0]["content"] == "北京天气怎么样"
    assert b.context.messages[0]["content"] == "帮我写周报"

    set_current_session(b)
    r = todo("list")
    assert "窗口2的待办" in r.output and "窗口1的待办" not in r.output

    set_current_session(None)


def test_switch_and_continue(tmp_path):
    """切换会话后继续对话，上下文正确。"""
    config = make_config(tmp_path)
    llm = MockLLM()
    manager = SessionManager(config, llm)
    a = manager.create()
    a.context.add_user("第一轮问题")
    a.context.add_assistant(assistant_msg("第一轮回答"))

    # 切换（重新 get）后继续
    a2 = manager.get(a.id)
    assert a2 is a
    assert len(a2.context.messages) == 2
    assert a2.context.messages[0]["content"] == "第一轮问题"
    assert a2.context.messages[1]["content"] == "第一轮回答"


def test_persistence_roundtrip(tmp_path):
    """save → load 后 todo 与历史都在。"""
    config = make_config(tmp_path)
    llm = MockLLM()
    manager = SessionManager(config, llm)
    s = manager.create()
    s.context.add_user("你好")
    s.context.add_assistant(assistant_msg("你好呀"))
    set_current_session(s)
    todo("add", item="持久化待办")
    set_current_session(None)
    sid = s.id

    # 用全新的 SessionManager 重新加载
    manager2 = SessionManager(config, llm)
    s2 = manager2.get(sid)
    assert s2 is not None
    assert [m["content"] for m in s2.context.messages] == ["你好", "你好呀"]
    assert [m["role"] for m in s2.context.messages] == ["user", "assistant"]
    assert s2.todo[0]["text"] == "持久化待办"
    assert s2.todo[0]["done"] is False


def test_list_and_remove(tmp_path):
    config = make_config(tmp_path)
    llm = MockLLM()
    manager = SessionManager(config, llm)
    a = manager.create()
    b = manager.create()
    ids = {s.id for s in manager.list()}
    assert a.id in ids and b.id in ids
    assert manager.remove(a.id) is True
    assert manager.get(a.id) is None
    assert manager.remove("nonexistent") is False


def test_list_excludes_trace_files(tmp_path):
    """trace 日志文件（<id>.trace.jsonl）不应被当成会话列出。"""
    config = make_config(tmp_path)
    llm = MockLLM()
    manager = SessionManager(config, llm)
    s = manager.create()

    # 模拟 trace 日志文件与一个真实会话文件共存
    with open(os.path.join(manager.sessions_dir, f"{s.id}.trace.jsonl"), "w", encoding="utf-8") as f:
        f.write("{}\n")
    with open(os.path.join(manager.sessions_dir, "deadbeef.jsonl"), "w", encoding="utf-8") as f:
        f.write('{"type": "meta", "meta": {"created_at": "2026-01-01T00:00:00+00:00"}}\n')

    ids = {x.id for x in manager.list()}
    assert s.id in ids
    assert "deadbeef" in ids
    assert f"{s.id}.trace" not in ids