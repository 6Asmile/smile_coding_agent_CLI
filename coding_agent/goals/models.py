"""Goal Loop 的状态与决策模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from coding_agent.goals.errors import GoalValidationError

MAX_GOAL_CHARACTERS = 4_000
MAX_EVALUATION_REASON_CHARACTERS = 2_000


class GoalDecisionAction(StrEnum):
    """Stop Gate 对当前 Agent 停止请求作出的明确决策。"""

    ALLOW = "allow"
    ACHIEVED = "achieved"
    BLOCK = "block"
    DEFER = "defer"
    ERROR = "error"
    LIMIT = "limit"
    IMPOSSIBLE = "impossible"
    CANCELLED = "cancelled"


def normalize_goal_condition(condition: str) -> str:
    """校验并规范化会话级 Goal 文本。"""

    if not isinstance(condition, str):
        raise GoalValidationError("Goal condition 必须是字符串")

    normalized = condition.strip()
    if not normalized:
        raise GoalValidationError("Goal condition 不能为空")
    if len(normalized) > MAX_GOAL_CHARACTERS:
        raise GoalValidationError(
            f"Goal condition 超过字符上限：{len(normalized)} > {MAX_GOAL_CHARACTERS}"
        )
    return normalized


@dataclass(frozen=True, slots=True)
class GoalEvaluation:
    """独立 evaluator 对目标完成度作出的结构化判断。"""

    ok: bool
    reason: str
    impossible: bool

    def __post_init__(self) -> None:
        if type(self.ok) is not bool:
            raise GoalValidationError("Goal evaluation.ok 必须是布尔值")
        if type(self.impossible) is not bool:
            raise GoalValidationError("Goal evaluation.impossible 必须是布尔值")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise GoalValidationError("Goal evaluation.reason 必须是非空字符串")
        if len(self.reason.strip()) > MAX_EVALUATION_REASON_CHARACTERS:
            raise GoalValidationError("Goal evaluation.reason 超过字符上限")
        if self.ok and self.impossible:
            raise GoalValidationError("Goal evaluation 不能同时 ok 和 impossible")


@dataclass(slots=True)
class GoalState:
    """仅存在于当前进程会话中的 active Goal 状态。"""

    condition: str
    goal_id: str = field(default_factory=lambda: f"goal_{uuid4().hex[:16]}")
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    evaluation_count: int = 0
    evaluator_failure_count: int = 0
    consecutive_evaluator_failures: int = 0
    last_reason: str | None = None


@dataclass(frozen=True, slots=True)
class GoalDecision:
    """Goal Stop Gate 返回给 Harness 的稳定决策。"""

    action: GoalDecisionAction
    reason: str
    goal_active: bool
    goal_id: str | None
    evaluation_count: int
    feedback: str | None = None

    @property
    def should_continue_agent(self) -> bool:
        """只有 block 会把未完成原因送回同一个 Agent Loop。"""

        return self.action is GoalDecisionAction.BLOCK


@dataclass(frozen=True, slots=True)
class GoalStatus:
    """用于 CLI 或 API 查询的不可变状态快照。"""

    active: bool
    goal_id: str | None
    condition: str | None
    evaluation_count: int
    evaluator_failure_count: int
    last_reason: str | None
    last_action: GoalDecisionAction | None
