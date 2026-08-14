"""工具测试：calculator / search / todo / weather / registry。"""

from __future__ import annotations

import pytest

from miniagent.builtin_tools import (
    calculator,
    register_all,
    search,
    set_current_session,
    todo,
    weather,
)
from miniagent.tools import ToolRegistry


class DummySession:
    """测试用会话替身：仅提供 todo 列表与持久化钩子。"""

    def __init__(self):
        self.todo = []
        self.changed = 0

    def todo_changed(self):
        self.changed += 1


@pytest.fixture
def session():
    s = DummySession()
    set_current_session(s)
    yield s
    set_current_session(None)


# ---------------------------------------------------------------------------
# calculator
# ---------------------------------------------------------------------------


def test_calculator_basic():
    assert calculator("1+2*3").ok and "7" in calculator("1+2*3").output
    assert "5.0" in calculator("10/2").output
    assert "8" in calculator("2**3").output
    assert "1" in calculator("7%3").output
    assert "2" in calculator("7//3").output
    assert "9" in calculator("(1+2)*3").output
    assert "-5" in calculator("-5").output


def test_calculator_div_zero():
    r = calculator("1/0")
    assert not r.ok
    assert "除零" in r.error


def test_calculator_injection_rejected():
    for expr in ["__import__('os')", "1; rm -rf", "[].__class__", "os.system('ls')", "open('/etc/passwd')"]:
        r = calculator(expr)
        assert not r.ok, f"注入应被拒绝：{expr}"


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


def test_search_hit():
    r = search("天气")
    assert r.ok
    assert "mock" in r.output
    assert "天气" in r.output


def test_search_miss():
    r = search("不存在的关键词xyz")
    assert r.ok
    assert "无结果" in r.output


# ---------------------------------------------------------------------------
# todo
# ---------------------------------------------------------------------------


def test_todo_state_flow(session):
    r = todo("add", item="写周报")
    assert r.ok and "#1" in r.output
    r = todo("add", item="买牛奶")
    assert r.ok and "#2" in r.output
    r = todo("list")
    assert r.ok and "写周报" in r.output and "买牛奶" in r.output
    r = todo("done", index=1)
    assert r.ok
    r = todo("list")
    assert "✓" in r.output
    r = todo("remove", index=2)
    assert r.ok
    r = todo("list")
    assert "买牛奶" not in r.output


def test_todo_bad_action(session):
    r = todo("fly")
    assert not r.ok
    assert "未知操作" in r.error


def test_todo_missing_item(session):
    r = todo("add")
    assert not r.ok


def test_todo_done_unknown_id(session):
    r = todo("done", index=99)
    assert not r.ok


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------


def test_weather_structure():
    r = weather("北京")
    assert r.ok
    assert "北京" in r.output
    assert "mock" in r.output
    # 同一城市结果稳定
    assert weather("北京").output == r.output


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_all(registry)
    return registry


def test_registry_list_and_openai_format():
    registry = _registry()
    names = {t["function"]["name"] for t in registry.to_openai_tools()}
    assert names == {"calculator", "search", "todo", "weather"}
    for t in registry.to_openai_tools():
        assert t["type"] == "function"
        assert "description" in t["function"]
        assert "parameters" in t["function"]
    assert registry.get("calculator") is not None
    assert registry.get("nope") is None
    assert len(registry.list()) == 4


def test_execute_validation_failure():
    registry = _registry()
    # 缺必填参数
    r = registry.execute("calculator", {})
    assert not r.ok and "expr" in r.error
    # 类型错误
    r = registry.execute("calculator", {"expr": 123})
    assert not r.ok and "类型错误" in r.error
    # 未知工具
    r = registry.execute("unknown_tool", {})
    assert not r.ok


def test_execute_success_and_error_result():
    registry = _registry()
    r = registry.execute("calculator", {"expr": "1+1"})
    assert r.ok and "2" in r.output and r.duration_ms >= 0
    r = registry.execute("calculator", {"expr": "1/0"})
    assert not r.ok and "除零" in r.error