"""S17 使用的会话级短期上下文与 Goal 所有权。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from coding_agent.goals import GoalController


@dataclass(slots=True)
class AgentSession:
    """跨多个用户轮次复用短期消息与 active Goal。"""

    goal_controller: GoalController
    messages: list[dict[str, Any]] = field(default_factory=list)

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
