"""后台 Job 与 Agent Loop 之间的生命周期协调。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic
from typing import Any

from coding_agent.background.manager import (
    BackgroundManager,
)
from coding_agent.background.models import (
    BackgroundJob,
)
from coding_agent.background.notifications import (
    format_background_notifications,
)
from coding_agent.command_tools import (
    MAX_COMMAND_TIMEOUT_SECONDS,
)

# 本地命令最多运行 30 秒。
#
# 额外增加 5 秒，用于进程终止、输出读取、
# Job 状态发布和线程调度。
DEFAULT_BACKGROUND_STOP_WAIT_SECONDS = (
    MAX_COMMAND_TIMEOUT_SECONDS + 5
)


class BackgroundStopStatus(StrEnum):
    """Agent 尝试结束时的后台任务收尾结果。"""

    # 没有未消费通知，也没有仍在运行的 Job。
    CLEAR = "clear"

    # 等待期间至少注入了一条终态通知，
    # Agent 应继续一轮，让模型看到真实结果。
    NOTIFICATIONS_INJECTED = (
        "notifications_injected"
    )

    # 在最大收尾时间内仍有 Job 没有进入终态。
    WAIT_TIMED_OUT = "wait_timed_out"


@dataclass(frozen=True, slots=True)
class BackgroundStopOutcome:
    """一次 Agent 停止前后台收尾的结构化结果。"""

    status: BackgroundStopStatus

    # 本次已经注入上下文的终态 Job。
    injected_jobs: tuple[BackgroundJob, ...]

    # 收尾超时后仍然运行的 Job。
    running_jobs: tuple[BackgroundJob, ...]

    @property
    def should_continue_agent(self) -> bool:
        """
        是否应让 Agent 再进行一轮模型调用。

        只有注入了新的真实后台结果时才需要继续。
        """

        return (
            self.status
            == BackgroundStopStatus.NOTIFICATIONS_INJECTED
        )


def inject_available_background_notifications(
    *,
    messages: list[dict[str, Any]],
    manager: BackgroundManager,
) -> tuple[BackgroundJob, ...]:
    """
    将当前已经完成的后台通知注入消息历史。

    如果没有通知，不修改 messages。
    """

    completed_jobs = manager.drain_notifications()

    if not completed_jobs:
        return ()

    notification_text = (
        format_background_notifications(
            completed_jobs
        )
    )

    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": notification_text,
                }
            ],
        }
    )

    return completed_jobs


def settle_background_jobs_before_stop(
    *,
    messages: list[dict[str, Any]],
    manager: BackgroundManager,
    timeout_seconds: float = (
        DEFAULT_BACKGROUND_STOP_WAIT_SECONDS
    ),
) -> BackgroundStopOutcome:
    """
    在 Agent 结束前等待全部后台 Job 进入终态。

    该函数使用一个总时间预算，而不是让每个 Job
    分别等待 timeout_seconds。

    多个 Job 并行运行时，全部共享同一个收尾期限。
    """

    if (
        not isinstance(timeout_seconds, int | float)
        or isinstance(timeout_seconds, bool)
        or timeout_seconds < 0
    ):
        raise ValueError(
            "timeout_seconds 必须是大于等于 0 的数字"
        )

    deadline = monotonic() + timeout_seconds
    injected_jobs: list[BackgroundJob] = []

    # 先排空模型生成回答期间已经完成的 Job。
    injected_jobs.extend(
        inject_available_background_notifications(
            messages=messages,
            manager=manager,
        )
    )

    while manager.has_running_jobs:
        remaining_seconds = (
            deadline - monotonic()
        )

        if remaining_seconds <= 0:
            break

        notification_ready = (
            manager.wait_for_notification(
                timeout_seconds=remaining_seconds,
            )
        )

        # 无论 wait_for_notification() 返回什么，
        # 都再排空一次队列。
        #
        # 这样可以覆盖“等待刚超时时 Job 恰好完成”
        # 的边界竞态。
        injected_jobs.extend(
            inject_available_background_notifications(
                messages=messages,
                manager=manager,
            )
        )

        if not notification_ready:
            break

    # 循环退出到读取 running_jobs 之间，
    # 仍可能有最后一个 Job 刚好完成。
    # 再做一次最终排空，避免丢失边界通知。
    injected_jobs.extend(
        inject_available_background_notifications(
            messages=messages,
            manager=manager,
        )
    )

    running_jobs = manager.list_running_jobs()

    if running_jobs:
        return BackgroundStopOutcome(
            status=(
                BackgroundStopStatus.WAIT_TIMED_OUT
            ),
            injected_jobs=tuple(injected_jobs),
            running_jobs=running_jobs,
        )

    if injected_jobs:
        return BackgroundStopOutcome(
            status=(
                BackgroundStopStatus.NOTIFICATIONS_INJECTED
            ),
            injected_jobs=tuple(injected_jobs),
            running_jobs=(),
        )

    return BackgroundStopOutcome(
        status=BackgroundStopStatus.CLEAR,
        injected_jobs=(),
        running_jobs=(),
    )


def format_unfinished_background_jobs(
    jobs: tuple[BackgroundJob, ...],
) -> str:
    """
    格式化收尾超时后的未完成 Job 警告。

    该警告会加入最终回答或最终总结上下文，
    防止 Agent 把未知状态描述成执行成功。
    """

    if not jobs:
        raise ValueError(
            "jobs 不能为空"
        )

    job_lines: list[str] = []

    for job in jobs:
        command_display = json.dumps(
            [
                job.program,
                *job.arguments,
            ],
            ensure_ascii=False,
        )

        job_lines.append(
            f"- {job.job_id}："
            f"status={job.status.value}，"
            f"command={command_display}，"
            f"timeout={job.timeout_seconds}s"
        )

    return (
        "后台任务收尾等待超时，以下 Job 仍未完成：\n"
        + "\n".join(job_lines)
        + "\n这些 Job 的最终执行结果尚未得到验证，"
        "因此不能声称相关命令或测试已经通过。"
    )
