"""Teammate 的持久消息与任务工作循环。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from coding_agent.tasks.errors import TaskSystemError
from coding_agent.tasks.models import (
    TaskRecord,
    TaskStatus,
)
from coding_agent.tasks.service import (
    TaskService,
)
from coding_agent.teams.file_mailbox import (
    FileMessageBus,
)
from coding_agent.teams.models import (
    TeamMessage,
    TeamMessageKind,
    validate_agent_name,
    validate_message_content,
)
from coding_agent.teams.protocols import TeamProtocolManager
from coding_agent.teams.registry import (
    TeammateRecord,
    TeammateStatus,
)
from coding_agent.teams.runtime import (
    TeammateRuntimeContext,
)

DEFAULT_TEAM_IDLE_WAIT_SECONDS = 0.25
MAX_TEAM_IDLE_WAIT_SECONDS = 10.0


def validate_idle_wait_seconds(
    value: object,
) -> float:
    """验证 teammate 空闲轮询间隔。"""

    if (
        not isinstance(
            value,
            int | float,
        )
        or isinstance(value, bool)
    ):
        raise TypeError(
            "idle_wait_seconds 必须是数字"
        )

    normalized = float(value)

    if not (
        0.01
        <= normalized
        <= MAX_TEAM_IDLE_WAIT_SECONDS
    ):
        raise ValueError(
            "idle_wait_seconds 必须位于 "
            f"0.01 到 "
            f"{MAX_TEAM_IDLE_WAIT_SECONDS} "
            "秒之间"
        )

    return normalized


@dataclass(frozen=True, slots=True)
class TeammateWorkItem:
    """
    交给 teammate 执行器的一次工作输入。

    一次工作可以同时包含：

    - teammate 的稳定身份；
    - 一个已经认领的 Task；
    - 本轮从 Mailbox 消费的消息。
    """

    teammate: TeammateRecord
    task: TaskRecord | None
    messages: tuple[TeamMessage, ...]

    def render_prompt(self) -> str:
        """
        把结构化工作输入转换为模型提示词。

        这里保留结构化对象，
        只有进入模型边界时才渲染成文本。
        """

        sections = [
            "# Teammate 身份",
            f"名称：{self.teammate.name}",
            f"职责：{self.teammate.role}",
            "",
            "# 启动指令",
            self.teammate.prompt,
        ]

        if self.task is not None:
            sections.extend(
                [
                    "",
                    "# 当前认领任务",
                    json.dumps(
                        self.task.to_dict(),
                        ensure_ascii=False,
                        indent=2,
                    ),
                ]
            )
        else:
            sections.extend(
                [
                    "",
                    "# 当前认领任务",
                    "无",
                ]
            )

        sections.extend(
            [
                "",
                "# 本轮 Inbox 消息",
            ]
        )

        if not self.messages:
            sections.append("无")
        else:
            for message in self.messages:
                sections.append(
                    "- "
                    f"[{message.kind.value}] "
                    f"from={message.sender}: "
                    f"{message.content}"
                )

        sections.extend(
            [
                "",
                "# 执行要求",
                (
                    "请根据当前任务和 Inbox 消息完成本轮工作，"
                    "只报告真实完成的结果。"
                ),
            ]
        )

        return "\n".join(sections)


@dataclass(frozen=True, slots=True)
class TeammateExecutionResult:
    """真实 Teammate Agent Loop 的一次收束结果。"""

    content: str
    task_completed: bool = True


# Executor 是真正的工作执行边界。
#
# 当前离线测试会注入普通 Python 函数；
# 下一阶段再注入真实 Coding Agent Loop。
TeammateExecutor = Callable[
    [TeammateWorkItem],
    str | TeammateExecutionResult,
]


class TeammateWorkerLoop:
    """
    把 Mailbox、TaskService 和执行器连接为持久工作循环。

    该对象本身可调用，
    因而可以直接作为 TeammateRuntime.spawn() 的 worker。
    """

    def __init__(
        self,
        *,
        teammate: TeammateRecord,
        message_bus: FileMessageBus,
        task_service: TaskService,
        executor: TeammateExecutor,
        lead_name: str = "lead",
        protocol_manager: TeamProtocolManager | None = None,
        idle_wait_seconds: float = (
            DEFAULT_TEAM_IDLE_WAIT_SECONDS
        ),
    ) -> None:
        if not isinstance(
            teammate,
            TeammateRecord,
        ):
            raise TypeError(
                "teammate 必须是 TeammateRecord"
            )

        if not isinstance(
            message_bus,
            FileMessageBus,
        ):
            raise TypeError(
                "message_bus 必须是 FileMessageBus"
            )

        if not isinstance(
            task_service,
            TaskService,
        ):
            raise TypeError(
                "task_service 必须是 TaskService"
            )

        if not callable(executor):
            raise TypeError(
                "executor 必须是可调用对象"
            )

        self._teammate = teammate
        self._message_bus = message_bus
        self._task_service = task_service
        self._executor = executor
        self._lead_name = validate_agent_name(
            lead_name,
            field_name="Lead 名称",
        )
        self._protocol_manager = protocol_manager
        self._idle_wait_seconds = (
            validate_idle_wait_seconds(
                idle_wait_seconds
            )
        )

    def __call__(
        self,
        context: TeammateRuntimeContext,
    ) -> None:
        """运行持久循环，并保证任意失败不会永久占住 in_progress 任务。"""

        try:
            self._run_loop(context)
        except Exception as error:
            assignment = self._task_service.active_assignment(owner=context.name)
            if assignment is not None:
                try:
                    self._task_service.release(
                        task_id=assignment.task_id,
                        owner=context.name,
                    )
                except TaskSystemError as cleanup_error:
                    error.add_note(f"Teammate 失败后的任务释放也失败：{cleanup_error}")
            raise

    def _run_loop(
        self,
        context: TeammateRuntimeContext,
    ) -> None:
        """持续处理 Inbox 消息和可认领任务。"""

        if context.name != self._teammate.name:
            raise ValueError(
                "Runtime Context 与 Teammate 身份不一致："
                f"{context.name} != "
                f"{self._teammate.name}"
            )

        while not context.stop_requested:
            messages = tuple(
                self._message_bus.read_inbox(
                    context.name
                )
            )

            shutdown_requests = [
                message
                for message in messages
                if message.kind is TeamMessageKind.SHUTDOWN_REQUEST
            ]
            if shutdown_requests:
                if self._protocol_manager is None:
                    raise RuntimeError("收到关机协议消息，但没有配置 ProtocolManager")
                # Teammate 每次只在一个 Agent Loop 原子步骤结束后读取 Inbox，
                # 因此此处确认不会中断正在执行的真实工具调用。
                self._protocol_manager.acknowledge_shutdown(
                    context.name,
                    shutdown_requests[0].request_id,
                )
                return

            assignment = (
                self._task_service.active_assignment(
                    owner=context.name
                )
            )

            if (
                context.status is TeammateStatus.WAITING_APPROVAL
                and not messages
            ):
                self._message_bus.wait_for_messages(
                    context.name,
                    timeout_seconds=self._idle_wait_seconds,
                )
                continue

            # 如果当前没有恢复中的任务，
            # 才尝试从任务板原子认领下一项。
            if (
                assignment is None
                and not context.stop_requested
            ):
                assignment = (
                    self._task_service.claim_next(
                        owner=context.name
                    )
                )
                if assignment is not None and self._protocol_manager is not None:
                    self._protocol_manager.assignment_changed(
                        context.name,
                        task_id=assignment.task_id,
                    )

            if (
                assignment is None
                and not messages
            ):
                if context.stop_requested:
                    return

                context.mark_idle()

                # FileMessageBus 的 Condition
                # 只能由新消息立即唤醒。
                #
                # 新 Task 的创建目前不会通知 Mailbox，
                # 因此还需要一个有限时间的轮询，
                # 到期后重新扫描 Task Board。
                self._message_bus.wait_for_messages(
                    context.name,
                    timeout_seconds=(
                        self._idle_wait_seconds
                    ),
                )

                continue

            # 一旦已经消费消息或认领任务，
            # 即使此时收到平滑停止请求，
            # 也应完成手头工作后再退出。
            #
            # mark_working() 返回 False 仅表示
            # Registry 已进入 STOPPING，
            # 不表示刚刚取得的工作可以静默丢弃。
            context.mark_working()

            work_item = TeammateWorkItem(
                teammate=self._teammate,
                task=assignment,
                messages=messages,
            )

            raw_result = self._executor(
                work_item
            )
            if isinstance(raw_result, TeammateExecutionResult):
                result = validate_message_content(raw_result.content)
                task_completed = raw_result.task_completed
            else:
                result = validate_message_content(raw_result)
                task_completed = True

            if assignment is not None and task_completed:
                latest = self._task_service.get(assignment.task_id)
                if latest.status is TaskStatus.COMPLETED:
                    completed = latest
                else:
                    # 普通字符串 Executor 只用于确定性离线测试；真实模型
                    # Executor 必须显式调用 complete_task。
                    completed, _ = self._task_service.complete(
                        task_id=assignment.task_id,
                        owner=context.name,
                    )

                # RESULT 与 IDLE_NOTIFICATION
                # 必须是两条独立事件。
                #
                # RESULT 表达任务产出；
                # IDLE_NOTIFICATION 表达资源状态。
                self._message_bus.send(
                    kind=TeamMessageKind.RESULT,
                    sender=context.name,
                    recipient=self._lead_name,
                    content=result,
                    task_id=completed.task_id,
                )

                ready_ids = [
                    task.task_id
                    for task in self._task_service.scan_ready_tasks()
                ]
                ready_text = (
                    ", ".join(ready_ids)
                    if ready_ids
                    else "无"
                )

                self._message_bus.send(
                    kind=(
                        TeamMessageKind.IDLE_NOTIFICATION
                    ),
                    sender=context.name,
                    recipient=self._lead_name,
                    content=(
                        f"Teammate {context.name} "
                        f"已完成任务 "
                        f"{completed.task_id}；"
                        f"当前可认领任务：{ready_text}"
                    ),
                    task_id=completed.task_id,
                )

                if self._protocol_manager is not None:
                    self._protocol_manager.assignment_changed(
                        context.name,
                        task_id=None,
                    )

            elif assignment is None:
                # 没有关联 Task 的 Inbox 工作
                # 仍然需要把执行结果返回给 Lead。
                self._message_bus.send(
                    kind=TeamMessageKind.RESULT,
                    sender=context.name,
                    recipient=self._lead_name,
                    content=result,
                )

            else:
                # 典型场景是 Teammate 已提交计划并进入 WAITING_APPROVAL。
                # 任务继续保持 IN_PROGRESS，不能因为本轮模型正常返回就误标完成。
                self._message_bus.send(
                    kind=TeamMessageKind.DIRECT,
                    sender=context.name,
                    recipient=self._lead_name,
                    content=result,
                    task_id=assignment.task_id,
                )

                if context.status is not TeammateStatus.WAITING_APPROVAL:
                    raise RuntimeError(
                        "Teammate Agent Loop 已结束，"
                        "但没有成功调用 complete_task"
                    )

            if context.stop_requested:
                return

            # WAITING_APPROVAL 由 ProtocolManager 控制；此时不能擅自改回 IDLE。
            if context.status is not TeammateStatus.WAITING_APPROVAL:
                context.mark_idle()
