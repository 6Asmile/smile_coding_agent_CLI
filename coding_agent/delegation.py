"""控制 Main Agent 对 Explorer 子 Agent 的委派。"""

from collections.abc import Callable
from dataclasses import dataclass

from coding_agent.subagents import run_explorer_subagent

# 一个 Explorer Runner 接收调查任务，返回调查报告。
ExplorerRunner = Callable[[str], str]

# 当前阶段每个根任务最多委派一次。
MAX_EXPLORER_DELEGATIONS = 1

# 委派任务不能无限增长，避免把完整对话和大段代码塞给子 Agent。
MAX_EXPLORER_TASK_CHARS = 1000


@dataclass(slots=True)
class ExplorerDelegator:
    """
    管理一个根任务中的 Explorer 委派预算。

    每次 run_agent 都应该创建独立实例，
    禁止把该对象作为跨任务共享的全局变量。
    """

    # 通过依赖注入允许离线测试使用假的 Explorer Runner。
    runner: ExplorerRunner = run_explorer_subagent

    # 当前根任务允许的最大委派次数。
    max_calls: int = MAX_EXPLORER_DELEGATIONS

    # 已经尝试执行的委派次数。
    used_calls: int = 0

    def __post_init__(self) -> None:
        """检查委派器自身配置。"""

        if self.max_calls < 1:
            raise ValueError("Explorer 最大委派次数必须大于等于 1")

    def delegate(self, task: str) -> str:
        """
        校验预算和任务边界，然后运行 Explorer。

        委派次数在调用 Explorer 之前增加：
        即使 Explorer 执行失败，这次尝试也会消耗预算，
        防止失败后无限重试。
        """

        normalized_task = task.strip()

        if not normalized_task:
            raise ValueError("Explorer 委派任务不能为空")

        if len(normalized_task) > MAX_EXPLORER_TASK_CHARS:
            raise ValueError(
                "Explorer 委派任务过长："
                f"{len(normalized_task)} > "
                f"{MAX_EXPLORER_TASK_CHARS}"
            )

        if self.used_calls >= self.max_calls:
            raise ValueError(
                "当前根任务的 Explorer 委派次数已经耗尽："
                f"{self.used_calls}/{self.max_calls}"
            )

        # 在真正调用前消耗预算。
        # 即使子 Agent 失败，也不能无限重试。
        self.used_calls += 1

        return self.runner(normalized_task)