"""会话级 Goal 状态机与 Agent Stop Gate。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coding_agent.goals.errors import GoalValidationError
from coding_agent.goals.evaluator import GoalEvaluator
from coding_agent.goals.models import (
    GoalDecision,
    GoalDecisionAction,
    GoalState,
    GoalStatus,
    normalize_goal_condition,
)

DEFAULT_MAX_GOAL_EVALUATIONS = 8
DEFAULT_MAX_CONSECUTIVE_EVALUATOR_FAILURES = 2


class GoalController:
    """
    管理单个 CLI 会话的 active Goal，并在 Agent 准备停止时作出决策。

    Goal 不写入长期 Memory，也不跨进程恢复。这样可避免旧任务目标在未来会话中
    意外劫持 Agent。只有 achieved 或显式 cancel 会清除 active Goal。
    """

    def __init__(
        self,
        *,
        evaluator: GoalEvaluator,
        max_evaluations: int = DEFAULT_MAX_GOAL_EVALUATIONS,
        max_consecutive_evaluator_failures: int = (DEFAULT_MAX_CONSECUTIVE_EVALUATOR_FAILURES),
    ) -> None:
        if type(max_evaluations) is not int or max_evaluations < 1:
            raise GoalValidationError("max_evaluations 必须是正整数")
        if (
            type(max_consecutive_evaluator_failures) is not int
            or max_consecutive_evaluator_failures < 1
        ):
            raise GoalValidationError("max_consecutive_evaluator_failures 必须是正整数")

        self._evaluator = evaluator
        self._max_evaluations = max_evaluations
        self._max_consecutive_evaluator_failures = max_consecutive_evaluator_failures
        self._active_goal: GoalState | None = None
        self._last_decision: GoalDecision | None = None

    @property
    def active_goal(self) -> GoalState | None:
        return self._active_goal

    @property
    def last_decision(self) -> GoalDecision | None:
        return self._last_decision

    def set_goal(self, condition: str) -> GoalState:
        """设置或替换当前会话 Goal；先校验，非法输入不会覆盖旧 Goal。"""

        normalized = normalize_goal_condition(condition)
        self._active_goal = GoalState(condition=normalized)
        self._last_decision = None
        return self._active_goal

    def cancel_goal(self, reason: str = "用户取消 Goal") -> GoalDecision:
        """显式取消当前 Goal；取消与 achieved 是仅有的清除路径。"""

        state = self._active_goal
        if state is None:
            return self._remember(
                GoalDecision(
                    action=GoalDecisionAction.ALLOW,
                    reason="当前没有 active Goal",
                    goal_active=False,
                    goal_id=None,
                    evaluation_count=0,
                )
            )

        normalized_reason = reason.strip() if isinstance(reason, str) else ""
        if not normalized_reason:
            raise GoalValidationError("Goal 取消原因不能为空")

        self._active_goal = None
        return self._remember(
            GoalDecision(
                action=GoalDecisionAction.CANCELLED,
                reason=normalized_reason,
                goal_active=False,
                goal_id=state.goal_id,
                evaluation_count=state.evaluation_count,
            )
        )

    def status(self) -> GoalStatus:
        state = self._active_goal
        return GoalStatus(
            active=state is not None,
            goal_id=state.goal_id if state else None,
            condition=state.condition if state else None,
            evaluation_count=state.evaluation_count if state else 0,
            evaluator_failure_count=state.evaluator_failure_count if state else 0,
            last_reason=state.last_reason if state else None,
            last_action=self._last_decision.action if self._last_decision else None,
        )

    def return_control_for_limit(self, reason: str) -> GoalDecision:
        """Harness 自身轮次耗尽时保留 Goal，并记录明确的 limit 终态。"""

        state = self._active_goal
        if state is None:
            return self._remember(
                GoalDecision(
                    action=GoalDecisionAction.ALLOW,
                    reason="没有 active Goal",
                    goal_active=False,
                    goal_id=None,
                    evaluation_count=0,
                )
            )
        normalized_reason = reason.strip() if isinstance(reason, str) else ""
        if not normalized_reason:
            raise GoalValidationError("Goal limit 原因不能为空")
        state.last_reason = normalized_reason
        return self._remember(
            self._active_decision(
                state,
                GoalDecisionAction.LIMIT,
                normalized_reason,
            )
        )

    async def evaluate_after_turn(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        has_pending_async_work: bool = False,
    ) -> GoalDecision:
        """在主模型不再调用工具时执行独立 Stop Gate。"""

        state = self._active_goal
        if state is None:
            return self._remember(
                GoalDecision(
                    action=GoalDecisionAction.ALLOW,
                    reason="没有 active Goal，允许正常结束",
                    goal_active=False,
                    goal_id=None,
                    evaluation_count=0,
                )
            )

        if has_pending_async_work:
            # 后台任务尚未产生终态证据时不能误判，也不能消耗 evaluator 预算。
            return self._remember(
                self._active_decision(
                    state,
                    GoalDecisionAction.DEFER,
                    "仍有异步任务未完成，等待 Harness 注入终态通知",
                )
            )

        if state.evaluation_count >= self._max_evaluations:
            return self._remember(
                self._active_decision(
                    state,
                    GoalDecisionAction.LIMIT,
                    "Goal evaluator 已达到评估次数上限；目标保持 active，控制权交还用户",
                )
            )

        if state.consecutive_evaluator_failures >= self._max_consecutive_evaluator_failures:
            return self._remember(
                self._active_decision(
                    state,
                    GoalDecisionAction.ERROR,
                    "Goal evaluator 连续失败达到上限；目标保持 active，控制权交还用户",
                )
            )

        state.evaluation_count += 1
        try:
            evaluation = await self._evaluator.evaluate(
                condition=state.condition,
                messages=messages,
            )
        except Exception as error:  # noqa: BLE001 - evaluator 是外部隔离边界
            state.evaluator_failure_count += 1
            state.consecutive_evaluator_failures += 1
            state.last_reason = f"{type(error).__name__}: {error}"
            return self._remember(
                self._active_decision(
                    state,
                    GoalDecisionAction.ERROR,
                    state.last_reason,
                )
            )

        state.consecutive_evaluator_failures = 0
        state.last_reason = evaluation.reason

        if evaluation.ok:
            # 只有可核验证据满足目标时才自动清除 active Goal。
            self._active_goal = None
            return self._remember(
                GoalDecision(
                    action=GoalDecisionAction.ACHIEVED,
                    reason=evaluation.reason,
                    goal_active=False,
                    goal_id=state.goal_id,
                    evaluation_count=state.evaluation_count,
                )
            )

        if evaluation.impossible:
            return self._remember(
                self._active_decision(
                    state,
                    GoalDecisionAction.IMPOSSIBLE,
                    evaluation.reason,
                )
            )

        if state.evaluation_count >= self._max_evaluations:
            return self._remember(
                self._active_decision(
                    state,
                    GoalDecisionAction.LIMIT,
                    (f"Goal 尚未满足且评估次数已耗尽：{evaluation.reason}。目标保持 active"),
                )
            )

        feedback = (
            "独立 Goal evaluator 判定目标尚未完成。\n"
            f"缺失证据或步骤：{evaluation.reason}\n"
            "请继续执行，并用真实工具结果证明目标已经满足。"
        )
        return self._remember(
            self._active_decision(
                state,
                GoalDecisionAction.BLOCK,
                evaluation.reason,
                feedback=feedback,
            )
        )

    @staticmethod
    def _active_decision(
        state: GoalState,
        action: GoalDecisionAction,
        reason: str,
        *,
        feedback: str | None = None,
    ) -> GoalDecision:
        return GoalDecision(
            action=action,
            reason=reason,
            goal_active=True,
            goal_id=state.goal_id,
            evaluation_count=state.evaluation_count,
            feedback=feedback,
        )

    def _remember(self, decision: GoalDecision) -> GoalDecision:
        self._last_decision = decision
        return decision
