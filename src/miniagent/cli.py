"""终端 REPL：python -m miniagent 入口。

命令：/new（新会话）、/list（列出会话）、/switch <id>（切换）、/rm <id>（删除）、
/exit（退出）；普通输入即对话。

界面：显示 session id、LLM 模型、每条工具调用（含耗时与结果摘要）、最终答案；
错误显示为红色错误行。支持管道输入（如 `echo "..." | python -m miniagent` 跑完即退出）。
"""

from __future__ import annotations

import json
import sys

from .builtin_tools import register_all
from .config import get_config
from .llm import LLMClient
from .parser import AssistantMessage
from .runtime import AgentRuntime
from .session import SessionManager
from .tools import ToolRegistry

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
RESET = "\033[0m"


def _build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_all(registry)
    return registry


def _run_and_print(
    runtime: AgentRuntime,
    text: str,
    verbose: bool,
) -> None:
    """执行一轮对话并打印结果。"""
    result = runtime.run(text)
    if isinstance(result, str):
        print(f"{RED}{result}{RESET}")
        return
    if verbose and result.thinking:
        print(f"{YELLOW}[思考] {result.thinking}{RESET}")
    print(f"{result.content}")


def _make_tool_callback() -> callable:
    """返回实时打印工具调用的回调。"""

    def on_tool_call(name: str, args: dict, result) -> None:
        status = "ok" if result.ok else "失败"
        summary = result.output if result.ok else (result.error or "")
        print(f"{GREEN}[工具] {name}({json.dumps(args, ensure_ascii=False)}) → {status} {result.duration_ms}ms{RESET}")
        print(f"  {summary[:200]}{'…' if len(summary) > 200 else ''}")

    return on_tool_call


def main() -> None:
    """CLI 入口。"""
    config = get_config()
    if not config.llm_api_key:
        print(f"{RED}错误：未配置 AGENT_LLM_API_KEY（或 EDA_AI_API_KEY）环境变量。{RESET}", file=sys.stderr)
        sys.exit(1)

    llm = LLMClient(config)
    registry = _build_registry()
    manager = SessionManager(config, llm)
    current = manager.create()
    verbose = "-v" in sys.argv

    print(f"{CYAN}[会话] {current.id} | 模型: {config.llm_model}{RESET}")

    # 管道模式：读入全部输入，跑完即退出
    if not sys.stdin.isatty():
        data = sys.stdin.read().strip()
        if data:
            runtime = AgentRuntime(config, llm, registry, current, tool_call_callback=_make_tool_callback())
            _run_and_print(runtime, data, verbose)
        return

    # REPL 模式
    while True:
        try:
            line = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            if line == "/exit":
                break
            elif line == "/new":
                current = manager.create()
                print(f"{CYAN}[会话] 已切换到新会话 {current.id}{RESET}")
            elif line == "/list":
                sessions = manager.list()
                if not sessions:
                    print("  （暂无会话）")
                for s in sessions:
                    print(f"  {s.id}  （创建于 {s.created_at[:19]}，待办 {len(s.todo)} 条）")
            elif line.startswith("/switch"):
                parts = line.split()
                sid = parts[1] if len(parts) > 1 else ""
                s = manager.get(sid) if sid else None
                if s is None:
                    print(f"{RED}未找到会话 {sid}{RESET}")
                else:
                    current = s
                    print(f"{CYAN}[会话] 已切换到 {current.id}{RESET}")
            elif line.startswith("/rm"):
                parts = line.split()
                sid = parts[1] if len(parts) > 1 else ""
                if sid and manager.remove(sid):
                    print(f"{CYAN}已删除会话 {sid}{RESET}")
                else:
                    print(f"{RED}未找到会话 {sid}{RESET}")
            else:
                print(f"{YELLOW}未知命令：{line}（可用：/new /list /switch <id> /rm <id> /exit）{RESET}")
            continue

        runtime = AgentRuntime(config, llm, registry, current, tool_call_callback=_make_tool_callback())
        _run_and_print(runtime, line, verbose)