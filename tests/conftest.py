"""pytest 公共设施：MockLLM（可编程脚本式响应）与运行时构建辅助。

所有测试均使用 MockLLM，不调用真实 API。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from miniagent.builtin_tools import register_all
from miniagent.config import Config
from miniagent.llm import LLMError
from miniagent.runtime import AgentRuntime
from miniagent.session import Session, SessionManager
from miniagent.tools import ToolRegistry
from miniagent.trace import TraceLogger


class MockToolCall:
    """模拟 OpenAI 响应中的 tool_call 对象。"""

    def __init__(self, name: str, arguments: dict | str, id: str = "call_1"):
        self.id = id
        self.type = "function"
        args = json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else arguments
        self.function = SimpleNamespace(name=name, arguments=args)


class MockMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class MockChoice:
    def __init__(self, message):
        self.message = message


class MockResponse:
    """模拟 OpenAI chat completions 响应。"""

    def __init__(self, content=None, tool_calls=None, usage=None):
        self.choices = [MockChoice(MockMessage(content, tool_calls))]
        self.usage = usage or SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)


class MockLLM:
    """可编程脚本式 LLM：按调用次数依次返回预设响应。

    - responses：依次弹出的响应列表；
    - default：响应耗尽后一直返回的兜底响应；
    - fail=True：每次调用都抛 LLMError（模拟 API 持续失败）。
    """

    def __init__(self, responses=None, default=None, fail=False):
        self.responses = list(responses or [])
        self.default = default
        self.fail = fail
        self.calls: list[dict] = []  # 记录每次调用的 messages/tools

    def chat(self, messages, tools=None):
        self.calls.append({"messages": messages, "tools": tools})
        if self.fail:
            raise LLMError("mock LLM 调用失败")
        if self.responses:
            return self.responses.pop(0)
        if self.default is not None:
            return self.default
        raise LLMError("MockLLM 响应耗尽")


@pytest.fixture
def mock_llm():
    """MockLLM fixture。"""
    return MockLLM()


def assistant_msg(content: str = "", tool_calls=None) -> SimpleNamespace:
    """构造 AssistantMessage 形状的替身（供 context.add_assistant 直接使用）。"""
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def make_config(tmp_path, **overrides) -> Config:
    """构造测试用 Config（sessions 目录指向 tmp_path）。"""
    base = dict(
        llm_base_url="http://mock",
        llm_api_key="mock-key",
        llm_model="mock-model",
        sessions_dir=str(tmp_path / "sessions"),
    )
    base.update(overrides)
    return Config(**base)


def make_session(config: Config, llm) -> Session:
    """创建会话（含持久化）。"""
    return SessionManager(config, llm).create()


def make_runtime(tmp_path, mock=None, config_overrides=None, tool_call_callback=None):
    """构建一个完整可用的 AgentRuntime（内置工具 + MockLLM + 独立会话）。"""
    config = make_config(tmp_path, **(config_overrides or {}))
    llm = mock or MockLLM()
    registry = ToolRegistry()
    register_all(registry)
    session = make_session(config, llm)
    trace = TraceLogger(session.id, config.sessions_dir)
    runtime = AgentRuntime(config, llm, registry, session, trace=trace, tool_call_callback=tool_call_callback)
    return runtime, session, config