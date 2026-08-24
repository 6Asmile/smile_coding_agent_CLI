"""Cron Scheduler 领域异常。"""


class CronValidationError(ValueError):
    """
    Cron 表达式或定时任务数据不符合领域契约。

    继承 ValueError，表示调用者提供的值本身非法；
    它不表示磁盘、线程或模型供应商发生故障。
    """


class CronJobNotFoundError(FileNotFoundError):
    """指定的 Cron Job 不存在。"""


class CronJobRevisionConflictError(RuntimeError):
    """
    Cron Job 的实际 revision 与调用方预期不一致。

    这表示调用方持有的状态已经过期，
    不能继续覆盖磁盘中的较新状态。
    """
