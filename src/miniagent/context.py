"""上下文管理：消息历史、轮次/长度上限、压缩（摘要/降级截断）、超长工具结果截断。

ContextManager 持有完整消息列表（OpenAI chat 格式），是 Agent 记忆的核心载体：
- 什么进 context：用户输入、助手消息（含思考与工具调用）、工具结果、摘要；
- 何时压缩：对话轮次 > CONTEXT_MAX_TURNS 或估算 token > CONTEXT_MAX_TOKENS；
- 压缩策略：保留最近 N 轮完整消息，更早的合并成文本交给 LLM 生成"对话摘要"
  （system 角色放最前，内容前缀 [摘要]）；摘要失败降级为丢弃最老一半；
- 超长工具结果：单条 > TOOL_RESULT_MAX_CHARS 时截断并附注。
"""

from __future__ import annotations

from typing import Any, Callable

from .config import Config

# 摘要生成提示词
_SUMMARY_PROMPT = (
    "请对以下 Agent 对话历史生成一段简洁的中文摘要。必须保留：\n"
    "1. 用户的目标与需求\n"
    "2. 关键事实（用户提供的信息、查询结果）\n"
    "3. 已使用的工具与结果\n"
    "4. 未完成的事项\n"
    "只输出摘要本身，不要任何前缀或解释。\n\n"
    "对话历史：\n{text}"
)


def _messages_to_text(messages: list[dict]) -> str:
    """把消息列表合并成一段可读文本（供摘要使用）。"""
    lines: list[str] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            lines.append(f"用户：{content}")
        elif role == "assistant":
            for tc in m.get("tool_calls", []) or []:
                fn = tc["function"]
                lines.append(f"助手（调用工具 {fn['name']}，参数 {fn['arguments']}）")
            if content:
                lines.append(f"助手：{content}")
        elif role == "tool":
            lines.append(f"工具结果：{content}")
        elif role == "system":
            lines.append(f"系统：{content}")
    return "\n".join(lines)


class ContextManager:
    """会话上下文管理器。"""

    def __init__(
        self,
        session_id: str,
        llm_client: Any,
        config: Config,
        persist: Callable[[dict], None] | None = None,
    ):
        self.session_id = session_id
        self.llm_client = llm_client
        self.config = config
        self.messages: list[dict] = []
        self._persist = persist  # 持久化回调（由 SessionManager 注入）

    # ------------------------------------------------------------------
    # 添加消息
    # ------------------------------------------------------------------

    def add_user(self, content: str) -> None:
        """添加用户消息。"""
        msg = {"role": "user", "content": content}
        self.messages.append(msg)
        self._emit({"type": "message", **msg})

    def add_assistant(self, parsed: Any) -> None:
        """添加助手消息（含可能的 tool_calls）。"""
        msg: dict[str, Any] = {"role": "assistant", "content": parsed.content}
        if parsed.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                for tc in parsed.tool_calls
            ]
        self.messages.append(msg)
        self._emit({"type": "message", **msg})

    def add_tool_result(self, tool_call_id: str, output: str) -> None:
        """添加工具结果消息（超长自动截断）。"""
        msg = {"role": "tool", "tool_call_id": tool_call_id, "content": self._truncate(output)}
        self.messages.append(msg)
        self._emit({"type": "message", **msg})

    def _truncate(self, text: str) -> str:
        """超长工具结果截断。"""
        limit = self.config.tool_result_max_chars
        if len(text) > limit:
            return text[:limit] + "（结果过长已截断）"
        return text

    # ------------------------------------------------------------------
    # 压缩判定
    # ------------------------------------------------------------------

    def turn_count(self) -> int:
        """对话轮次：以用户消息计数（user+assistant 算一轮）。"""
        return sum(1 for m in self.messages if m["role"] == "user")

    def estimate_tokens(self) -> int:
        """估算 token 数：字符数 / 3 的简单近似。"""
        total = 0
        for m in self.messages:
            total += len(str(m.get("content", ""))) // 3
            for tc in m.get("tool_calls", []) or []:
                total += len(tc["function"]["arguments"]) // 3
        return total

    def should_compress(self) -> bool:
        """是否触发压缩（轮次超限或 token 超限，满足其一）。"""
        return self.turn_count() > self.config.context_max_turns or (
            self.estimate_tokens() > self.config.context_max_tokens
        )

    def maybe_compress(self) -> dict | None:
        """若需要压缩则执行，返回压缩信息（供 trace 记录）；否则返回 None。"""
        if not self.should_compress():
            return None
        return self.compress()

    # ------------------------------------------------------------------
    # 压缩
    # ------------------------------------------------------------------

    def compress(self) -> dict:
        """执行压缩：保留最近 N 轮，更早的生成摘要放最前；失败降级为截断。"""
        before = len(self.messages)
        keep = self.config.context_keep_recent_turns
        user_indices = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        if len(user_indices) <= keep:
            # 消息太少，无需压缩
            return {"before": before, "after": before, "mode": "none"}

        split_idx = user_indices[-keep]
        old = self.messages[:split_idx]
        recent = self.messages[split_idx:]

        summary = self._summarize(_messages_to_text(old))
        if summary is None:
            # 降级：丢弃最老的一半，保留摘要说明消息
            drop = len(old) // 2
            self.messages = [
                {"role": "system", "content": "[摘要] 历史过长且摘要生成失败，已截断最老的部分消息。"}
            ] + old[drop:] + recent
            mode = "truncate"
        else:
            self.messages = [{"role": "system", "content": f"[摘要] {summary}"}] + recent
            mode = "summary"

        after = len(self.messages)
        # 持久化：整段消息快照（reset），保证加载时不会恢复已被压缩掉的旧消息
        self._emit({"type": "reset", "messages": self.messages})
        self._emit({"type": "summary", "before": before, "after": after, "mode": mode, "content": summary or ""})
        return {"before": before, "after": after, "mode": mode}

    def _summarize(self, text: str) -> str | None:
        """调用 LLM 生成对话摘要；失败返回 None（由调用方降级）。"""
        try:
            resp = self.llm_client.chat([{"role": "user", "content": _SUMMARY_PROMPT.format(text=text)}])
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _emit(self, event: dict) -> None:
        """把事件交给持久化回调（追加写 JSONL）。"""
        if self._persist:
            self._persist(event)