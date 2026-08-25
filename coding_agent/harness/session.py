"""S17 使用的会话级短期上下文与 Goal 所有权。"""

from __future__ import annotations

import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from coding_agent.goals import GoalController
from coding_agent.session_store import SessionRepository


@dataclass(slots=True)
class AgentSession:
    """跨多个用户轮次复用短期消息与 active Goal。"""

    goal_controller: GoalController
    messages: list[dict[str, Any]] = field(default_factory=list)
    on_commit: Callable[[list[dict[str, Any]]], None] | None = None

    def prepare_turn(self, user_query: str) -> list[dict[str, Any]]:
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("会话用户任务不能为空")
        return [
            *deepcopy(self.messages),
            {"role": "user", "content": user_query},
        ]

    def commit(self, messages: list[dict[str, Any]]) -> None:
        """只在根任务形成稳定返回边界后提交本轮短期上下文。"""

        if not isinstance(messages, list):
            raise TypeError("会话 messages 必须是列表")
        self.messages = deepcopy(messages)
        if self.on_commit is not None:
            self.on_commit(self.messages)

    def clear(self) -> None:
        """清空当前 Session 的短期消息；Goal 由调用方按需取消。"""

        self.messages.clear()
        if self.on_commit is not None:
            self.on_commit(self.messages)


SESSION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


@dataclass(slots=True)
class SessionManager:
    """管理相互隔离的多个通用 AgentSession。

    Session 本身不绑定业务类型；持久化是否启用由 Repository 决定：
    - 会话切换不会污染其他主题的上下文；
    - 每个 Session 仍复用已有 Memory Recall 和 Context Pipeline；
    - 配置 PostgreSQL Repository 后，进程重启可以恢复消息快照。
    """

    session_factory: Callable[[], AgentSession]
    repository: SessionRepository | None = None
    sessions: dict[str, AgentSession] = field(default_factory=dict)
    active_name: str = "default"

    def __post_init__(self) -> None:
        if not callable(self.session_factory):
            raise TypeError("session_factory 必须是可调用对象")
        if self.repository is not None:
            self.repository.initialize()

        persisted_names = self.repository.list_names() if self.repository is not None else []
        names = list(dict.fromkeys(["default", *persisted_names, *self.sessions]))

        for name in names:
            if name not in self.sessions:
                self.sessions[name] = self.session_factory()
            self._bind(name, self.sessions[name])
            if self.repository is not None and name in persisted_names:
                self.sessions[name].messages = self.repository.load_messages(name)

        if self.repository is not None and "default" not in persisted_names:
            self.repository.create("default")
        if self.active_name not in self.sessions:
            raise ValueError("active_name 必须对应一个已存在的 Session")

    @property
    def active(self) -> AgentSession:
        """返回当前活动 Session。"""

        return self.sessions[self.active_name]

    def create(self, name: str, *, switch: bool = True) -> AgentSession:
        """创建一个空 Session；默认创建后立即切换过去。"""

        self._validate_name(name)
        if name in self.sessions:
            raise ValueError(f"Session 已存在：{name}")
        session = self.session_factory()
        if self.repository is not None:
            self.repository.create(name)
        self.sessions[name] = session
        self._bind(name, session)
        if switch:
            self.active_name = name
        return session

    def use(self, name: str) -> AgentSession:
        """切换到已有 Session，不创建隐式会话。"""

        if name not in self.sessions:
            raise KeyError(f"Session 不存在：{name}")
        self.active_name = name
        return self.active

    def clear(self) -> None:
        """清空当前 Session 的短期上下文。"""

        self.active.clear()

    def describe(self) -> list[dict[str, Any]]:
        """返回稳定的状态摘要，不暴露消息正文。"""

        return [
            {
                "name": name,
                "active": name == self.active_name,
                "message_count": len(session.messages),
                "has_active_goal": session.goal_controller.active_goal is not None,
            }
            for name, session in self.sessions.items()
        ]

    @staticmethod
    def _validate_name(name: str) -> None:
        if not isinstance(name, str) or SESSION_NAME_PATTERN.fullmatch(name) is None:
            raise ValueError(
                "Session 名称必须以字母或数字开头，只能包含字母、数字、下划线和短横线，"
                "长度为 1-32"
            )

    def _bind(self, name: str, session: AgentSession) -> None:
        """把 Session 的提交回调绑定到对应持久化名称。"""

        if self.repository is None:
            return

        session.on_commit = lambda messages, session_name=name: self.repository.save_messages(
            session_name,
            messages,
        )
