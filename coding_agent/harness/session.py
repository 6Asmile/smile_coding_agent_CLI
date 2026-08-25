"""S17 使用的会话级短期上下文与 Goal 所有权。"""

from __future__ import annotations

import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coding_agent.goals import GoalController
from coding_agent.session_store import SessionRepository


@dataclass(slots=True)
class AgentSession:
    """跨多个用户轮次复用短期消息与 active Goal。"""

    goal_controller: GoalController
    messages: list[dict[str, Any]] = field(default_factory=list)
    on_commit: Callable[[list[dict[str, Any]]], None] | None = None
    # 这是宿主绑定的可信元数据，不属于模型消息，也不会进入长期 Memory。
    workspace_root: Path | None = None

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
    workspace_root: Path | None = None
    repository_namespace: str = ""

    def __post_init__(self) -> None:
        if not callable(self.session_factory):
            raise TypeError("session_factory 必须是可调用对象")
        if not isinstance(self.repository_namespace, str):
            raise TypeError("repository_namespace 必须是字符串")
        if self.repository_namespace and SESSION_NAME_PATTERN.fullmatch(
            self.repository_namespace
        ) is None:
            raise ValueError("repository_namespace 格式非法")
        if self.workspace_root is not None:
            self.workspace_root = Path(self.workspace_root).expanduser().resolve()

        if self.repository is not None:
            self.repository.initialize()

        persisted_names = self._list_logical_names()
        names = list(dict.fromkeys(["default", *persisted_names, *self.sessions]))

        for name in names:
            if name not in self.sessions:
                self.sessions[name] = self.session_factory()
            self._bind(name, self.sessions[name])
            self._bind_workspace(self.sessions[name])
            if self.repository is not None and name in persisted_names:
                self.sessions[name].messages = self.repository.load_messages(
                    self._storage_name(name)
                )

        if self.repository is not None and "default" not in persisted_names:
            self.repository.create(self._storage_name("default"))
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
            self.repository.create(self._storage_name(name))
        self._bind_workspace(session)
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
        """返回稳定的状态摘要，不暴露消息正文或 Session 内容。"""

        return [
            {
                "name": name,
                "active": name == self.active_name,
                "message_count": len(session.messages),
                "has_active_goal": session.goal_controller.active_goal is not None,
                "workspace_root": str(session.workspace_root) if session.workspace_root else None,
                # `name` 是给用户和模型看的逻辑名称；storage_name 才是
                # Repository 中实际使用的物理名称。两者分开展示，避免
                # 工作区命名空间看起来像另一个 Session。
                "storage_name": self._storage_name(name),
                "repository_namespace": self.repository_namespace or None,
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
            self._storage_name(session_name),
            messages,
        )

    def _bind_workspace(self, session: AgentSession) -> None:
        """让每个 Session 显式携带它所属的项目边界。"""

        if self.workspace_root is not None:
            session.workspace_root = self.workspace_root

    def _storage_name(self, name: str) -> str:
        if not self.repository_namespace:
            return name
        return f"{self.repository_namespace}--{name}"

    def _list_logical_names(self) -> list[str]:
        """只暴露当前工作区命名空间下的 Session 名称。"""

        if self.repository is None:
            return []
        stored_names = self.repository.list_names()
        if not self.repository_namespace:
            return [name for name in stored_names if "--" not in name]
        prefix = f"{self.repository_namespace}--"
        return [name.removeprefix(prefix) for name in stored_names if name.startswith(prefix)]
