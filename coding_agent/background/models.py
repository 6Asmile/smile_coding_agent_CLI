"""后台 Job 的领域模型和生命周期约束。"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import Final

# Background Job 使用独立 ID 空间，
# 避免和 S10 的 task_xxxxxxxx 持久化任务 ID 混淆。
BACKGROUND_JOB_ID_PATTERN = re.compile(
    r"^bg_[0-9a-f]{8}$"
)


class BackgroundJobStatus(StrEnum):
    """后台 Job 的最小生命周期状态。"""

    # Job 已经启动，后台线程正在等待子进程执行。
    RUNNING = "running"

    # 子进程正常退出，且退出代码为 0。
    COMPLETED = "completed"

    # 子进程返回非零退出代码，
    # 或者后台 Worker 自身发生异常。
    FAILED = "failed"

    # 子进程在规定时间内没有完成。
    TIMED_OUT = "timed_out"


# Background Job 一旦进入这些状态，
# 当前阶段就不允许再回到 RUNNING。
TERMINAL_BACKGROUND_JOB_STATUSES: Final[
    frozenset[BackgroundJobStatus]
] = frozenset(
    {
        BackgroundJobStatus.COMPLETED,
        BackgroundJobStatus.FAILED,
        BackgroundJobStatus.TIMED_OUT,
    }
)


def utc_now_text() -> str:
    """返回带时区、可排序的 UTC 时间字符串。"""

    return datetime.now(UTC).isoformat()


def _validate_non_empty_text(
    value: object,
    *,
    field_name: str,
) -> str:
    """校验并规范化不能为空的字符串字段。"""

    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} 必须是字符串"
        )

    normalized = value.strip()

    if not normalized:
        raise ValueError(
            f"{field_name}不能为空"
        )

    return normalized


def _validate_timestamp(
    value: object,
    *,
    field_name: str,
) -> str:
    """校验时间戳能够解析，并且包含时区信息。"""

    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} 必须是字符串"
        )

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"{field_name} 不是合法的 ISO 时间戳"
        ) from error

    if parsed.tzinfo is None:
        raise ValueError(
            f"{field_name} 必须包含时区"
        )

    return value


@dataclass(frozen=True, slots=True)
class BackgroundJob:
    """
    一次后台命令执行的不可变状态快照。

    BackgroundJob 描述的是“某一次命令执行”，
    不等同于 S10 中可以跨会话恢复的长期 Task。
    """

    # BackgroundManager 分配的执行 ID。
    job_id: str

    # 启动这个 Job 的原始模型工具调用 ID。
    # 该字段只用于审计和关联，不能在完成通知中
    # 再次作为 Tool Result ID 使用。
    source_tool_call_id: str

    # 发起后台执行的 Agent 名称。
    # 该身份必须由 Harness 注入，不能信任模型参数。
    agent_name: str

    # 受限程序名称，例如 python、pytest 或 ruff。
    program: str

    # 传给程序的参数。
    # 使用不可变元组，避免 Job 启动后参数被外部修改。
    arguments: tuple[str, ...]

    # 此次命令允许执行的最大秒数。
    timeout_seconds: int

    # 当前生命周期状态。
    status: BackgroundJobStatus

    # 命令输出。
    # 第一阶段直接保存在内存中；
    # 后续大输出可以迁移到文件或对象存储。
    output: str

    # 子进程退出代码。
    #
    # 正常成功通常为 0；
    # 命令失败通常为非零整数；
    # Worker 异常或超时时可能为 None。
    exit_code: int | None

    # Harness 或 Worker 层面的错误。
    #
    # 例如后台线程抛出异常、启动子进程失败等。
    # 普通命令返回非零退出码时，可以只记录 exit_code。
    error: str | None

    # Job 被 BackgroundManager 接受的时间。
    started_at: str

    # Job 进入终态的时间。
    # RUNNING 状态时必须为 None。
    finished_at: str | None

    def __post_init__(self) -> None:
        """校验 Background Job 的结构和状态不变量。"""

        if (
            not isinstance(self.job_id, str)
            or not BACKGROUND_JOB_ID_PATTERN.fullmatch(
                self.job_id
            )
        ):
            raise ValueError(
                f"后台 Job ID 非法：{self.job_id!r}"
            )

        _validate_non_empty_text(
            self.source_tool_call_id,
            field_name="source_tool_call_id",
        )

        _validate_non_empty_text(
            self.agent_name,
            field_name="agent_name",
        )

        _validate_non_empty_text(
            self.program,
            field_name="program",
        )

        if not isinstance(self.arguments, tuple):
            raise TypeError(
                "arguments 必须是字符串元组"
            )

        if not all(
            isinstance(argument, str)
            for argument in self.arguments
        ):
            raise TypeError(
                "arguments 中的每一项都必须是字符串"
            )

        if (
            not isinstance(self.timeout_seconds, int)
            or isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds < 1
        ):
            raise ValueError(
                "timeout_seconds 必须是大于等于 1 的整数"
            )

        if not isinstance(
            self.status,
            BackgroundJobStatus,
        ):
            raise TypeError(
                "status 必须是 BackgroundJobStatus"
            )

        if not isinstance(self.output, str):
            raise TypeError(
                "output 必须是字符串"
            )

        if (
            self.exit_code is not None
            and (
                not isinstance(self.exit_code, int)
                or isinstance(self.exit_code, bool)
            )
        ):
            raise TypeError(
                "exit_code 必须是整数或 None"
            )

        if self.error is not None:
            _validate_non_empty_text(
                self.error,
                field_name="error",
            )

        _validate_timestamp(
            self.started_at,
            field_name="started_at",
        )

        if self.finished_at is not None:
            _validate_timestamp(
                self.finished_at,
                field_name="finished_at",
            )

        self._validate_state_invariants()

    def _validate_state_invariants(self) -> None:
        """校验不同生命周期状态对应的数据约束。"""

        if self.status == BackgroundJobStatus.RUNNING:
            if self.finished_at is not None:
                raise ValueError(
                    "RUNNING Job 不能包含 finished_at"
                )

            if self.exit_code is not None:
                raise ValueError(
                    "RUNNING Job 不能包含 exit_code"
                )

            if self.error is not None:
                raise ValueError(
                    "RUNNING Job 不能包含 error"
                )

            return

        # RUNNING 之外的三个状态都是终态，
        # 必须记录结束时间。
        if self.finished_at is None:
            raise ValueError(
                f"{self.status.value} Job 必须包含 "
                "finished_at"
            )

        if self.status == BackgroundJobStatus.COMPLETED:
            if self.exit_code != 0:
                raise ValueError(
                    "COMPLETED Job 的 exit_code 必须为 0"
                )

            if self.error is not None:
                raise ValueError(
                    "COMPLETED Job 不能包含 error"
                )

            return

        if self.status == BackgroundJobStatus.FAILED:
            # FAILED 可以来自两类失败：
            #
            # 1. 子进程正常启动，但返回非零退出代码；
            # 2. Worker 或子进程启动过程发生异常，
            #    此时 exit_code 可能为 None，但必须有 error。
            if self.exit_code == 0:
                raise ValueError(
                    "FAILED Job 的 exit_code 不能为 0"
                )

            if (
                self.exit_code is None
                and self.error is None
            ):
                raise ValueError(
                    "FAILED Job 至少需要非零 exit_code "
                    "或 error"
                )

            return

        if self.status == BackgroundJobStatus.TIMED_OUT:
            if self.exit_code is not None:
                raise ValueError(
                    "TIMED_OUT Job 的 exit_code 必须为 None"
                )

            if self.error is None:
                raise ValueError(
                    "TIMED_OUT Job 必须包含超时错误说明"
                )

    @classmethod
    def start(
        cls,
        *,
        job_id: str,
        source_tool_call_id: str,
        agent_name: str,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundJob:
        """创建一条初始状态为 RUNNING 的后台 Job。"""

        return cls(
            job_id=job_id,
            source_tool_call_id=source_tool_call_id,
            agent_name=agent_name,
            program=_validate_non_empty_text(
                program,
                field_name="program",
            ).lower(),
            arguments=arguments,
            timeout_seconds=timeout_seconds,
            status=BackgroundJobStatus.RUNNING,
            output="",
            exit_code=None,
            error=None,
            started_at=utc_now_text(),
            finished_at=None,
        )

    @property
    def is_terminal(self) -> bool:
        """返回当前 Job 是否已经进入终态。"""

        return (
            self.status
            in TERMINAL_BACKGROUND_JOB_STATUSES
        )

    def complete(
        self,
        *,
        output: str,
    ) -> BackgroundJob:
        """把 RUNNING Job 转换为成功完成状态。"""

        self._ensure_running()

        return replace(
            self,
            status=BackgroundJobStatus.COMPLETED,
            output=output,
            exit_code=0,
            error=None,
            finished_at=utc_now_text(),
        )

    def fail(
        self,
        *,
        output: str,
        exit_code: int | None,
        error: str | None = None,
    ) -> BackgroundJob:
        """
        把 RUNNING Job 转换为失败状态。

        子进程返回非零退出码时，exit_code 使用真实值；
        Worker 自身异常时，exit_code 可以是 None，
        但必须提供 error。
        """

        self._ensure_running()

        return replace(
            self,
            status=BackgroundJobStatus.FAILED,
            output=output,
            exit_code=exit_code,
            error=error,
            finished_at=utc_now_text(),
        )

    def time_out(
        self,
        *,
        output: str,
        error: str = "后台命令执行超时",
    ) -> BackgroundJob:
        """把 RUNNING Job 转换为超时状态。"""

        self._ensure_running()

        return replace(
            self,
            status=BackgroundJobStatus.TIMED_OUT,
            output=output,
            exit_code=None,
            error=error,
            finished_at=utc_now_text(),
        )

    def _ensure_running(self) -> None:
        """只有 RUNNING Job 才允许进入终态。"""

        if self.status != BackgroundJobStatus.RUNNING:
            raise ValueError(
                f"后台 Job {self.job_id} 当前为 "
                f"{self.status.value}，不能再次转换状态"
            )
