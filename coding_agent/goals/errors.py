"""Goal Loop 的领域错误。"""


class GoalError(RuntimeError):
    """Goal Loop 无法安全继续时抛出的基础异常。"""


class GoalValidationError(GoalError):
    """Goal、控制器参数或 evaluator 输出不符合契约。"""


class GoalEvaluationError(GoalError):
    """独立 evaluator 没有返回可信的结构化判断。"""
