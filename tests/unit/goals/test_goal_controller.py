"""GoalController 会话状态机测试。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from coding_agent.goals import (
    MAX_GOAL_CHARACTERS,
    GoalController,
    GoalDecisionAction,
    GoalEvaluation,
    GoalValidationError,
)


class QueueEvaluator:
    """按队列返回结果，并记录真实评估次数。"""

    def __init__(self, *results: GoalEvaluation | Exception) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, Sequence[Mapping[str, Any]]]] = []

    async def evaluate(
        self,
        *,
        condition: str,
        messages: Sequence[Mapping[str, Any]],
    ) -> GoalEvaluation:
        self.calls.append((condition, messages))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


MESSAGES = [{"role": "user", "content": "请完成测试"}]


def test_goal_rejects_empty_and_oversized_condition_without_replacing_old_goal() -> None:
    evaluator = QueueEvaluator()
    controller = GoalController(evaluator=evaluator)
    original = controller.set_goal("pytest 通过")

    with pytest.raises(GoalValidationError, match="不能为空"):
        controller.set_goal("   ")
    assert controller.active_goal is original

    with pytest.raises(GoalValidationError, match="字符上限"):
        controller.set_goal("x" * (MAX_GOAL_CHARACTERS + 1))
    assert controller.active_goal is original


@pytest.mark.asyncio
async def test_no_active_goal_allows_normal_stop() -> None:
    controller = GoalController(evaluator=QueueEvaluator())

    decision = await controller.evaluate_after_turn(messages=MESSAGES)

    assert decision.action is GoalDecisionAction.ALLOW
    assert decision.goal_active is False


@pytest.mark.asyncio
async def test_pending_async_work_defers_without_consuming_evaluation() -> None:
    evaluator = QueueEvaluator(GoalEvaluation(ok=True, reason="完成", impossible=False))
    controller = GoalController(evaluator=evaluator)
    state = controller.set_goal("等待后台任务完成")

    decision = await controller.evaluate_after_turn(
        messages=MESSAGES,
        has_pending_async_work=True,
    )

    assert decision.action is GoalDecisionAction.DEFER
    assert decision.goal_active is True
    assert state.evaluation_count == 0
    assert evaluator.calls == []


@pytest.mark.asyncio
async def test_unmet_goal_blocks_then_reaches_limit_and_stays_active() -> None:
    evaluator = QueueEvaluator(
        GoalEvaluation(ok=False, reason="还没有测试结果", impossible=False),
        GoalEvaluation(ok=False, reason="仍缺少退出码", impossible=False),
    )
    controller = GoalController(evaluator=evaluator, max_evaluations=2)
    state = controller.set_goal("pytest 退出码为 0")

    first = await controller.evaluate_after_turn(messages=MESSAGES)
    second = await controller.evaluate_after_turn(messages=MESSAGES)
    third = await controller.evaluate_after_turn(messages=MESSAGES)

    assert first.action is GoalDecisionAction.BLOCK
    assert first.should_continue_agent is True
    assert "真实工具结果" in (first.feedback or "")
    assert second.action is GoalDecisionAction.LIMIT
    assert third.action is GoalDecisionAction.LIMIT
    assert controller.active_goal is state
    assert state.evaluation_count == 2
    assert len(evaluator.calls) == 2


@pytest.mark.asyncio
async def test_achieved_goal_is_the_only_automatic_clear_path() -> None:
    evaluator = QueueEvaluator(
        GoalEvaluation(ok=True, reason="pytest 输出 12 passed", impossible=False)
    )
    controller = GoalController(evaluator=evaluator)
    state = controller.set_goal("所有测试通过")

    decision = await controller.evaluate_after_turn(messages=MESSAGES)

    assert decision.action is GoalDecisionAction.ACHIEVED
    assert decision.goal_id == state.goal_id
    assert controller.active_goal is None
    assert controller.status().active is False


@pytest.mark.asyncio
async def test_impossible_result_returns_control_but_keeps_goal_active() -> None:
    evaluator = QueueEvaluator(
        GoalEvaluation(
            ok=False,
            reason="缺少只有用户才能提供的凭证",
            impossible=True,
        )
    )
    controller = GoalController(evaluator=evaluator)
    state = controller.set_goal("发布到受保护环境")

    decision = await controller.evaluate_after_turn(messages=MESSAGES)

    assert decision.action is GoalDecisionAction.IMPOSSIBLE
    assert decision.goal_active is True
    assert controller.active_goal is state


@pytest.mark.asyncio
async def test_evaluator_failures_are_isolated_and_circuit_breaker_preserves_goal() -> None:
    evaluator = QueueEvaluator(
        RuntimeError("provider timeout"),
        RuntimeError("provider timeout again"),
        GoalEvaluation(ok=True, reason="不应执行", impossible=False),
    )
    controller = GoalController(
        evaluator=evaluator,
        max_evaluations=5,
        max_consecutive_evaluator_failures=2,
    )
    state = controller.set_goal("构建成功")

    first = await controller.evaluate_after_turn(messages=MESSAGES)
    second = await controller.evaluate_after_turn(messages=MESSAGES)
    third = await controller.evaluate_after_turn(messages=MESSAGES)

    assert first.action is GoalDecisionAction.ERROR
    assert second.action is GoalDecisionAction.ERROR
    assert third.action is GoalDecisionAction.ERROR
    assert "连续失败达到上限" in third.reason
    assert controller.active_goal is state
    assert state.evaluator_failure_count == 2
    assert state.evaluation_count == 2
    assert len(evaluator.calls) == 2


@pytest.mark.asyncio
async def test_success_after_transient_evaluator_failure_resets_failure_streak() -> None:
    evaluator = QueueEvaluator(
        RuntimeError("temporary"),
        GoalEvaluation(ok=False, reason="还差测试", impossible=False),
    )
    controller = GoalController(
        evaluator=evaluator,
        max_consecutive_evaluator_failures=2,
    )
    state = controller.set_goal("测试通过")

    await controller.evaluate_after_turn(messages=MESSAGES)
    decision = await controller.evaluate_after_turn(messages=MESSAGES)

    assert decision.action is GoalDecisionAction.BLOCK
    assert state.consecutive_evaluator_failures == 0
    assert state.evaluator_failure_count == 1


def test_cancel_explicitly_clears_goal() -> None:
    controller = GoalController(evaluator=QueueEvaluator())
    state = controller.set_goal("用户随后取消")

    decision = controller.cancel_goal("范围已经改变")

    assert decision.action is GoalDecisionAction.CANCELLED
    assert decision.goal_id == state.goal_id
    assert controller.active_goal is None
