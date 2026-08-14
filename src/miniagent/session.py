"""会话管理：独立 Session + SessionManager（JSONL 持久化）。

- Session：{id, created_at, context, todo, meta}，ContextManager 与 todo 状态互相独立；
- SessionManager：create/get/list/remove，id 用 uuid4 短前缀；
- 每个 session 一个 JSONL 文件（sessions/<id>.jsonl）追加写：user/assistant/tool
  消息、摘要事件、todo 变化都落盘；启动时可 load 恢复，加载失败不影响新会话创建。
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .config import Config
from .context import ContextManager


@dataclass
class Session:
    """一个独立会话。"""

    id: str
    created_at: str
    context: ContextManager
    todo: list = field(default_factory=list)  # 会话级待办（结构化记忆）
    meta: dict = field(default_factory=dict)
    _persist: Any = None  # 持久化回调（由 SessionManager 注入）

    def todo_changed(self) -> None:
        """待办变化时通知持久化。"""
        if self._persist:
            self._persist({"type": "todo", "todo": self.todo})


class SessionManager:
    """会话管理器：负责创建、查找、列出、删除与持久化。"""

    def __init__(self, config: Config, llm_client: Any):
        self.config = config
        self.llm_client = llm_client
        self.sessions_dir = config.sessions_dir
        os.makedirs(self.sessions_dir, exist_ok=True)
        self._sessions: dict[str, Session] = {}

    # ------------------------------------------------------------------
    # 基本操作
    # ------------------------------------------------------------------

    def create(self) -> Session:
        """创建新会话；若磁盘已有同名文件则恢复。"""
        session_id = uuid.uuid4().hex[:8]
        existing = self._load(session_id)
        if existing is not None:
            self._sessions[session_id] = existing
            return existing
        session = self._new_session(session_id)
        self._sessions[session_id] = session
        self._append(session_id, {"type": "meta", "meta": {"created_at": session.created_at}})
        return session

    def get(self, session_id: str) -> Session | None:
        """按 id 获取会话（内存没有则尝试从磁盘加载）。"""
        if session_id in self._sessions:
            return self._sessions[session_id]
        loaded = self._load(session_id)
        if loaded is not None:
            self._sessions[session_id] = loaded
        return loaded

    def list(self) -> list[Session]:
        """列出全部会话（含磁盘上已持久化的）。"""
        ids = set(self._sessions.keys())
        if os.path.isdir(self.sessions_dir):
            for f in os.listdir(self.sessions_dir):
                # 只认会话文件，排除 trace 日志（<id>.trace.jsonl）
                if f.endswith(".jsonl") and not f.endswith(".trace.jsonl"):
                    ids.add(f[: -len(".jsonl")])
        sessions = []
        for sid in sorted(ids):
            s = self.get(sid)
            if s is not None:
                sessions.append(s)
        return sessions

    def remove(self, session_id: str) -> bool:
        """删除会话（内存 + 磁盘文件）。"""
        self._sessions.pop(session_id, None)
        path = self._path(session_id)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def _path(self, session_id: str) -> str:
        return os.path.join(self.sessions_dir, f"{session_id}.jsonl")

    def _new_session(self, session_id: str) -> Session:
        session = Session(
            id=session_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            context=None,  # 先占位，下面绑定持久化回调后创建
        )
        session._persist = lambda event: self._append(session_id, event)
        session.context = ContextManager(session_id, self.llm_client, self.config, persist=session._persist)
        return session

    def _append(self, session_id: str, event: dict) -> None:
        """追加写一行 JSON 事件。"""
        path = self._path(session_id)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _load(self, session_id: str) -> Session | None:
        """从 JSONL 恢复会话；任何失败返回 None（不影响新会话创建）。"""
        path = self._path(session_id)
        if not os.path.exists(path):
            return None
        try:
            session = self._new_session(session_id)
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self._apply_event(session, json.loads(line))
            return session
        except Exception:
            return None

    def _apply_event(self, session: Session, event: dict) -> None:
        """把一条持久化事件应用到会话状态。"""
        etype = event.get("type")
        if etype == "message":
            msg = {k: v for k, v in event.items() if k != "type"}
            session.context.messages.append(msg)
        elif etype == "reset":
            # 压缩后的消息快照：整体替换，避免恢复已被压缩掉的旧消息
            session.context.messages = list(event.get("messages", []))
        elif etype == "todo":
            session.todo = list(event.get("todo", []))
        elif etype == "meta":
            session.meta.update(event.get("meta", {}))