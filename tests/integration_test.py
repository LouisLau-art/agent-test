"""真实 API 集成冒烟测试：默认跳过（无 AGENT_LLM_API_KEY 时）。

运行方式（需要真实 API key）：
    uv run pytest tests/integration_test.py -v
"""

from __future__ import annotations

import json
import os

import pytest

from miniagent.builtin_tools import register_all
from miniagent.config import get_config
from miniagent.llm import LLMClient
from miniagent.runtime import AgentRuntime
from miniagent.session import SessionManager
from miniagent.tools import ToolRegistry

pytestmark = pytest.mark.skipif(
    not os.environ.get("AGENT_LLM_API_KEY") and not os.environ.get("EDA_AI_API_KEY"),
    reason="未配置 AGENT_LLM_API_KEY / EDA_AI_API_KEY，跳过真实 API 冒烟测试",
)


def test_real_api_calculator_smoke(tmp_path):
    """真实 API 冒烟：calculator 工具调用链 + 最终回答。"""
    config = get_config()
    config.sessions_dir = str(tmp_path / "sessions")

    llm = LLMClient(config)
    registry = ToolRegistry()
    register_all(registry)
    session = SessionManager(config, llm).create()

    # 记录工具调用轨迹
    tool_trace: list[dict] = []

    def on_tool_call(name, args, result):
        tool_trace.append({"name": name, "args": args, "ok": result.ok, "output": result.output})

    runtime = AgentRuntime(config, llm, registry, session, tool_call_callback=on_tool_call)
    result = runtime.run("帮我算 123*456 并把 写周报 记入待办")

    # 工具调用轨迹
    print("\n=== 工具轨迹 ===")
    for t in tool_trace:
        print(f"  [工具] {t['name']}({json.dumps(t['args'], ensure_ascii=False)}) → ok={t['ok']}")
        print(f"          {t['output'][:200]}")

    answer = result.content if not isinstance(result, str) else result
    print(f"=== 最终答案 ===\n{answer}")

    assert tool_trace, "应至少发生一次工具调用"
    names = {t["name"] for t in tool_trace}
    assert "calculator" in names, f"应调用 calculator，实际：{names}"
    assert all(t["ok"] for t in tool_trace), "所有工具调用都应成功"

    # 待办确实写入会话
    assert any(t["text"] == "写周报" for t in session.todo), "写周报 应进入会话待办"