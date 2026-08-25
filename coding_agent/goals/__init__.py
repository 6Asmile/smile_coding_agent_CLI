"""S17 Goal Loop：会话级目标与独立完成度评估。"""

from coding_agent.goals.controller import (
    DEFAULT_MAX_CONSECUTIVE_EVALUATOR_FAILURES,
    DEFAULT_MAX_GOAL_EVALUATIONS,
    GoalController,
)
from coding_agent.goals.errors import (
    GoalError,
    GoalEvaluationError,
    GoalValidationError,
)
from coding_agent.goals.evaluator import (
    AnthropicGoalEvaluator,
    GoalEvaluator,
    parse_goal_evaluation,
)
from coding_agent.goals.models import (
    MAX_GOAL_CHARACTERS,
    GoalDecision,
    GoalDecisionAction,
    GoalEvaluation,
    GoalState,
    GoalStatus,
)
from coding_agent.goals.transcript import (
    DEFAULT_GOAL_TRANSCRIPT_CHARACTERS,
    TRANSCRIPT_OMISSION_MARKER,
    render_goal_transcript,
)

__all__ = [
    "DEFAULT_GOAL_TRANSCRIPT_CHARACTERS",
    "DEFAULT_MAX_CONSECUTIVE_EVALUATOR_FAILURES",
    "DEFAULT_MAX_GOAL_EVALUATIONS",
    "MAX_GOAL_CHARACTERS",
    "TRANSCRIPT_OMISSION_MARKER",
    "AnthropicGoalEvaluator",
    "GoalController",
    "GoalDecision",
    "GoalDecisionAction",
    "GoalError",
    "GoalEvaluation",
    "GoalEvaluationError",
    "GoalEvaluator",
    "GoalState",
    "GoalStatus",
    "GoalValidationError",
    "parse_goal_evaluation",
    "render_goal_transcript",
]
