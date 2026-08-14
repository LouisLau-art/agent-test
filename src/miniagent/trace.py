"""结构化执行日志：每个 session 一个 JSONL trace 文件（sessions/<id>.trace.jsonl）。

事件类型：user_input / llm_request / tool_call / llm_response / error /
context_compressed / final_answer。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any


class TraceLogger:
    """执行日志记录器。"""

    def __init__(self, session_id: str, sessions_dir: str):
        self.session_id = session_id
        self.path = os.path.join(sessions_dir, f"{session_id}.trace.jsonl")
        os.makedirs(sessions_dir, exist_ok=True)

    def _write(self, event: dict) -> None:
        event = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def log_user_input(self, content: str) -> None:
        self._write({"type": "user_input", "content": content})

    def log_llm_request(self, messages_count: int, prompt_tokens: int | None = None) -> None:
        self._write({"type": "llm_request", "messages_count": messages_count, "prompt_tokens": prompt_tokens})

    def log_tool_call(self, name: str, args: dict, ok: bool, output: str, duration_ms: int) -> None:
        self._write(
            {
                "type": "tool_call",
                "name": name,
                "args": args,
                "ok": ok,
                "output": output[:500],  # 输出摘要
                "duration_ms": duration_ms,
            }
        )

    def log_llm_response(self, content: str | None, tool_calls: list | None, usage: Any = None) -> None:
        # usage 对象不可 JSON 序列化，只提取关键字段
        usage_data = None
        if usage is not None:
            usage_data = {
                key: getattr(usage, key, None)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            }
        self._write(
            {"type": "llm_response", "content": content, "tool_calls": tool_calls, "usage": usage_data}
        )

    def log_error(self, message: str) -> None:
        self._write({"type": "error", "message": message})

    def log_context_compressed(self, before: int, after: int, mode: str) -> None:
        self._write({"type": "context_compressed", "before": before, "after": after, "mode": mode})

    def log_final_answer(self, content: str) -> None:
        self._write({"type": "final_answer", "content": content})