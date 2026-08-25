"""Workflow Runtime 的稳定错误边界。"""


class WorkflowError(RuntimeError):
    """所有可预期 Workflow 错误的基类。"""


class WorkflowInputError(WorkflowError):
    """工作流名称、参数、元数据或结构化输出不合法。"""


class WorkflowConflictError(WorkflowError):
    """同一个运行正在被其他执行者占用，或恢复参数不一致。"""


class WorkflowStorageError(WorkflowError):
    """工作流快照或 Journal 损坏、缺失或不可写。"""
