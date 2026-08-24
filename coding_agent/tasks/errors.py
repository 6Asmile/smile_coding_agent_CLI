"""任务系统的领域异常。"""


class TaskSystemError(Exception):
    """任务系统可预期错误的基类。"""


class TaskNotFoundError(TaskSystemError):
    """请求的任务不存在。"""


class TaskValidationError(TaskSystemError):
    """任务字段、依赖或状态转换不合法。"""


class TaskRevisionConflictError(TaskSystemError):
    """保存时发现磁盘记录已被其他执行路径更新。"""
