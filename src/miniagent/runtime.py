"""AgentRuntime：Agent 主循环与异常处理。

主循环：
1. context.add_user(user_input)，trace 记录；
2. 循环（最多 MAX_TOOL_ITERATIONS 次）：
   a. messages = [system_prompt] + context.history（含可能存在的摘要）；
   b. resp = llm.chat(messages, tools=tool_registry.to_openai_tools())；
   c. parsed = parser.parse(resp)；
   d. 若 parsed.tool_calls 非空：逐条执行，结果转 role=tool 消息回灌 context，
      trace 记录每次调用，继续循环；
   e. 否则 parsed 即最终答案，context.add_assistant 后返回。

异常处理：
- LLM API 失败（网络/5xx）：LLMClient 内部指数退避重试 3 次，仍失败返回友好错误；
- 工具执行失败：错误以 tool role 消息回灌 LLM，让其修正或换工具，不回滚；
- 解析失败/JSON 损坏：提示模型重新输出，重试一次；
- 输入为空/纯空白：直接提示用户。
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .builtin_tools import set_current_session
from .config import Config
from .llm import LLMError
from .parser import AssistantMessage, parse
from .session import Session
from .tools import ToolRegistry
from .trace import TraceLogger

# 系统提示词模板
_SYSTEM_PROMPT_TEMPLATE = """你是 miniagent，一个最小可用的通用 Agent，帮助用户完成任务。

## 可用工具
{tools}

## 使用规则
1. 需要工具时，使用 OpenAI function calling 格式调用工具，参数必须符合工具定义的 JSON Schema（缺少必填字段或类型错误会导致调用失败）。
2. 必须基于工具返回的结果回答用户，不得编造工具未返回的信息。
3. 工具调用失败时，根据错误信息修正参数后重试，或换用其他工具。
4. 任务不需要工具时直接回答用户。

## 回答格式
- 如需内部思考，可在回答中使用 [思考]...[/思考] 标记（不会展示给用户）。
- 最终回答使用简洁的中文。"""


class AgentRuntime:
    """Agent 运行时：驱动一次完整对话（用户输入 → 最终答案）。"""

    def __init__(
        self,
        config: Config,
        llm_client: Any,
        tools: ToolRegistry,
        session: Session,
        trace: TraceLogger | None = None,
        tool_call_callback: Callable[[str, dict, Any], None] | None = None,
    ):
        self.config = config
        self.llm_client = llm_client
        self.tools = tools
        self.session = session
        self.trace = trace or TraceLogger(session.id, config.sessions_dir)
        self.tool_call_callback = tool_call_callback  # CLI 用它实时打印工具调用

    # ------------------------------------------------------------------
    # 系统提示词
    # ------------------------------------------------------------------

    def _system_prompt(self) -> str:
        tool_lines = []
        for t in self.tools.to_openai_tools():
            fn = t["function"]
            tool_lines.append(
                f"- {fn['name']}：{fn['description']}（参数：{json.dumps(fn['parameters'], ensure_ascii=False)}）"
            )
        return _SYSTEM_PROMPT_TEMPLATE.format(tools="\n".join(tool_lines))

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def run(self, user_input: str) -> AssistantMessage | str:
        """处理一次用户输入，返回最终答案（AssistantMessage）或错误信息（str）。"""
        if not user_input or not user_input.strip():
            return "输入为空，请输入有效内容。"

        context = self.session.context
        context.add_user(user_input)
        self.trace.log_user_input(user_input)

        # 让 todo 等依赖会话的工具能访问当前 Session
        set_current_session(self.session)
        parse_retried = False
        try:
            for _ in range(self.config.max_tool_iterations):
                # 压缩检查（轮次/长度超限则先压缩）
                compressed = context.maybe_compress()
                if compressed:
                    self.trace.log_context_compressed(
                        compressed["before"], compressed["after"], compressed["mode"]
                    )

                messages = [{"role": "system", "content": self._system_prompt()}] + context.messages
                self.trace.log_llm_request(len(messages))

                try:
                    resp = self.llm_client.chat(messages, tools=self.tools.to_openai_tools())
                except LLMError as e:
                    self.trace.log_error(str(e))
                    return f"抱歉，LLM 服务暂时不可用：{e}"

                parsed = parse(resp)
                usage = getattr(resp, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
                self.trace.log_llm_response(
                    parsed.content,
                    [{"name": tc.name, "arguments": tc.arguments_json} for tc in parsed.tool_calls] or None,
                    usage,
                )

                # 解析失败：提示模型重新输出（仅重试一次）
                if parsed.error:
                    if parse_retried:
                        return "抱歉，无法解析模型的工具调用格式，请重试。"
                    parse_retried = True
                    context.add_user("你的工具调用格式无法解析，请重新输出。")
                    continue

                # 有工具调用：逐条执行，结果回灌 context，继续循环
                if parsed.tool_calls:
                    context.add_assistant(parsed)
                    for tc in parsed.tool_calls:
                        try:
                            args = json.loads(tc.arguments_json) if tc.arguments_json.strip() else {}
                            if not isinstance(args, dict):
                                args = {}
                        except json.JSONDecodeError:
                            args = {}
                        result = self.tools.execute(tc.name, args)
                        output = result.output if result.ok else (result.error or "工具调用失败")
                        self.trace.log_tool_call(tc.name, args, result.ok, output, result.duration_ms)
                        if self.tool_call_callback:
                            self.tool_call_callback(tc.name, args, result)
                        context.add_tool_result(tc.id, output)
                    continue

                # 最终答案
                context.add_assistant(parsed)
                self.trace.log_final_answer(parsed.content)
                return parsed

            return "已达到工具调用次数上限，请让用户补充信息。"
        finally:
            set_current_session(None)