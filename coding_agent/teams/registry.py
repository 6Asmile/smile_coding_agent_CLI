"""Agent Team 成员注册表和生命周期状态机。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from threading import RLock
from typing import Any

from coding_agent.teams.errors import (
    TeamMemberNotFoundError,
    TeamStateError,
    TeamValidationError,
)
from coding_agent.teams.models import (
    validate_agent_name,
)

# lead 是协调者身份，agent 是非团队模式下的默认身份。
# 它们不能被普通 Teammate 占用。
RESERVED_TEAM_MEMBER_NAMES = frozenset(
    {
        "lead",
        "agent",
    }
)

MAX_TEAMMATE_ROLE_CHARS = 200
MAX_TEAMMATE_PROMPT_CHARS = 20_000
MAX_TEAM_FAILURE_REASON_CHARS = 4_000


class TeammateStatus(StrEnum):
    """持久 Teammate 的生命周期状态。"""

    # 已登记，但运行线程尚未完成启动。
    STARTING = "starting"

    # 正在处理任务或模型轮次。
    WORKING = "working"

    # 当前没有执行任务，可以接收消息或认领任务。
    IDLE = "idle"

    # 已提交计划，等待 Lead 审批。
    WAITING_APPROVAL = "waiting_approval"

    # 已收到停止请求，正在进行收尾。
    STOPPING = "stopping"

    # 线程已经正常退出。
    STOPPED = "stopped"

    # 线程或 Agent Loop 因错误终止。
    FAILED = "failed"


TERMINAL_TEAMMATE_STATUSES = frozenset(
    {
        TeammateStatus.STOPPED,
        TeammateStatus.FAILED,
    }
)


# 状态转换必须由 Harness 显式控制。
#
# 如果允许从任意状态跳转到任意状态，
# Registry 就只能记录字符串，不能真正约束生命周期。
ALLOWED_TEAMMATE_TRANSITIONS: dict[
    TeammateStatus,
    frozenset[TeammateStatus],
] = {
    TeammateStatus.STARTING: frozenset(
        {
            TeammateStatus.WORKING,
            TeammateStatus.IDLE,
            TeammateStatus.STOPPING,
            TeammateStatus.FAILED,
        }
    ),
    TeammateStatus.WORKING: frozenset(
        {
            TeammateStatus.IDLE,
            TeammateStatus.WAITING_APPROVAL,
            TeammateStatus.STOPPING,
            TeammateStatus.FAILED,
        }
    ),
    TeammateStatus.IDLE: frozenset(
        {
            TeammateStatus.WORKING,
            TeammateStatus.WAITING_APPROVAL,
            TeammateStatus.STOPPING,
            TeammateStatus.FAILED,
        }
    ),
    TeammateStatus.WAITING_APPROVAL: (
        frozenset(
            {
                TeammateStatus.WORKING,
                TeammateStatus.STOPPING,
                TeammateStatus.FAILED,
            }
        )
    ),
    TeammateStatus.STOPPING: frozenset(
        {
            TeammateStatus.STOPPED,
            TeammateStatus.FAILED,
        }
    ),
    TeammateStatus.STOPPED: frozenset(),
    TeammateStatus.FAILED: frozenset(),
}


def team_registry_utc_now_text() -> str:
    """返回带 UTC 时区的成员状态时间。"""

    return datetime.now(UTC).isoformat()


def validate_teammate_name(
    name: object,
) -> str:
    """
    验证普通 Teammate 名称。

    lead 和 agent 是 Harness 保留身份，
    不能由模型注册为普通队友。
    """

    normalized = validate_agent_name(
        name,
        field_name="Teammate 名称",
    )

    if normalized in RESERVED_TEAM_MEMBER_NAMES:
        raise TeamValidationError(
            "Teammate 名称不能使用保留身份："
            f"{normalized}"
        )

    return normalized


def validate_teammate_role(
    role: object,
) -> str:
    """验证队友职责描述。"""

    if not isinstance(role, str):
        raise TeamValidationError(
            "Teammate role 必须是字符串"
        )

    normalized = role.strip()

    if not normalized:
        raise TeamValidationError(
            "Teammate role 不能为空"
        )

    if (
        len(normalized)
        > MAX_TEAMMATE_ROLE_CHARS
    ):
        raise TeamValidationError(
            "Teammate role 不能超过 "
            f"{MAX_TEAMMATE_ROLE_CHARS} "
            "个字符"
        )

    return normalized


def validate_teammate_prompt(
    prompt: object,
) -> str:
    """验证队友启动提示词。"""

    if not isinstance(prompt, str):
        raise TeamValidationError(
            "Teammate prompt 必须是字符串"
        )

    normalized = prompt.strip()

    if not normalized:
        raise TeamValidationError(
            "Teammate prompt 不能为空"
        )

    if (
        len(normalized)
        > MAX_TEAMMATE_PROMPT_CHARS
    ):
        raise TeamValidationError(
            "Teammate prompt 不能超过 "
            f"{MAX_TEAMMATE_PROMPT_CHARS} "
            "个字符"
        )

    return normalized


def validate_teammate_status(
    status: object,
) -> TeammateStatus:
    """把外部值转换为 TeammateStatus。"""

    try:
        return TeammateStatus(status)
    except (TypeError, ValueError) as error:
        raise TeamValidationError(
            f"Teammate 状态非法：{status!r}"
        ) from error


def validate_failure_reason(
    failure_reason: object,
) -> str:
    """验证 FAILED 状态对应的失败原因。"""

    if not isinstance(failure_reason, str):
        raise TeamValidationError(
            "failure_reason 必须是字符串"
        )

    normalized = failure_reason.strip()

    if not normalized:
        raise TeamValidationError(
            "FAILED 状态必须提供失败原因"
        )

    if (
        len(normalized)
        > MAX_TEAM_FAILURE_REASON_CHARS
    ):
        raise TeamValidationError(
            "failure_reason 不能超过 "
            f"{MAX_TEAM_FAILURE_REASON_CHARS} "
            "个字符"
        )

    return normalized


@dataclass(frozen=True, slots=True)
class TeammateRecord:
    """
    一个 Team Registry 成员快照。

    Record 不保存 Thread 对象或模型 Client，
    避免把运行时资源和领域状态耦合在一起。
    """

    name: str
    role: str
    prompt: str
    status: TeammateStatus
    revision: int
    registered_at: str
    updated_at: str
    failure_reason: str | None = None

    @classmethod
    def create(
        cls,
        *,
        name: str,
        role: str,
        prompt: str,
    ) -> TeammateRecord:
        """创建处于 STARTING 状态的成员。"""

        now = team_registry_utc_now_text()

        return cls(
            name=validate_teammate_name(
                name
            ),
            role=validate_teammate_role(
                role
            ),
            prompt=validate_teammate_prompt(
                prompt
            ),
            status=TeammateStatus.STARTING,
            revision=1,
            registered_at=now,
            updated_at=now,
            failure_reason=None,
        )

    def evolved(
        self,
        *,
        status: TeammateStatus,
        failure_reason: str | None = None,
    ) -> TeammateRecord:
        """返回 revision 递增的新状态快照。"""

        normalized_status = (
            validate_teammate_status(status)
        )

        if (
            normalized_status
            is TeammateStatus.FAILED
        ):
            normalized_failure = (
                validate_failure_reason(
                    failure_reason
                )
            )
        else:
            if failure_reason is not None:
                raise TeamValidationError(
                    "只有 FAILED 状态可以保存 "
                    "failure_reason"
                )

            normalized_failure = None

        return TeammateRecord(
            name=self.name,
            role=self.role,
            prompt=self.prompt,
            status=normalized_status,
            revision=self.revision + 1,
            registered_at=self.registered_at,
            updated_at=(
                team_registry_utc_now_text()
            ),
            failure_reason=(
                normalized_failure
            ),
        )

    def to_dict(
        self,
        *,
        include_prompt: bool = False,
    ) -> dict[str, Any]:
        """
        转换为可观察的成员状态。

        默认不暴露完整 prompt，
        防止 list_teammates 结果膨胀模型上下文。
        """

        payload: dict[str, Any] = {
            "name": self.name,
            "role": self.role,
            "status": self.status.value,
            "revision": self.revision,
            "registered_at": (
                self.registered_at
            ),
            "updated_at": self.updated_at,
            "failure_reason": (
                self.failure_reason
            ),
        }

        if include_prompt:
            payload["prompt"] = self.prompt

        return payload


class TeamRegistry:
    """
    保存当前进程中的 Team 成员状态。

    TeamRegistry 是状态真相来源；
    TeammateRuntime 负责驱动状态变化。
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._members: dict[
            str,
            TeammateRecord,
        ] = {}

    def register(
        self,
        *,
        name: str,
        role: str,
        prompt: str,
    ) -> TeammateRecord:
        """
        注册一个新的 Teammate。

        同名成员即使已经停止也不会被覆盖，
        避免旧消息和新身份发生混淆。
        """

        record = TeammateRecord.create(
            name=name,
            role=role,
            prompt=prompt,
        )

        with self._lock:
            if record.name in self._members:
                raise TeamStateError(
                    "Teammate 已经存在："
                    f"{record.name}"
                )

            self._members[
                record.name
            ] = record

            return record

    def get(
        self,
        name: object,
    ) -> TeammateRecord:
        """读取一个成员的不可变状态快照。"""

        normalized_name = (
            validate_teammate_name(name)
        )

        with self._lock:
            try:
                return self._members[
                    normalized_name
                ]
            except KeyError as error:
                raise TeamMemberNotFoundError(
                    "Teammate 不存在："
                    f"{normalized_name}"
                ) from error

    def exists(
        self,
        name: object,
    ) -> bool:
        """判断合法名称对应的成员是否已注册。"""

        normalized_name = (
            validate_teammate_name(name)
        )

        with self._lock:
            return (
                normalized_name
                in self._members
            )

    def list_all(
        self,
    ) -> list[TeammateRecord]:
        """按名称稳定排序列出全部成员。"""

        with self._lock:
            return [
                self._members[name]
                for name in sorted(
                    self._members
                )
            ]

    def list_active(
        self,
    ) -> list[TeammateRecord]:
        """列出尚未进入终态的成员。"""

        return [
            member
            for member in self.list_all()
            if (
                member.status
                not in (
                    TERMINAL_TEAMMATE_STATUSES
                )
            )
        ]

    def transition(
        self,
        *,
        name: object,
        next_status: TeammateStatus | str,
        failure_reason: str | None = None,
    ) -> TeammateRecord:
        """
        原子执行一次成员状态转换。

        相同状态重复提交视为幂等操作，
        不增加 revision。
        """

        normalized_name = (
            validate_teammate_name(name)
        )
        normalized_status = (
            validate_teammate_status(
                next_status
            )
        )

        with self._lock:
            try:
                current = self._members[
                    normalized_name
                ]
            except KeyError as error:
                raise TeamMemberNotFoundError(
                    "Teammate 不存在："
                    f"{normalized_name}"
                ) from error

            if current.status is normalized_status:
                if (
                    failure_reason is not None
                    and failure_reason
                    != current.failure_reason
                ):
                    raise TeamStateError(
                        "幂等状态转换不能修改 "
                        "failure_reason"
                    )

                return current

            allowed = (
                ALLOWED_TEAMMATE_TRANSITIONS[
                    current.status
                ]
            )

            if normalized_status not in allowed:
                raise TeamStateError(
                    "非法 Teammate 状态转换："
                    f"{current.status.value} "
                    f"-> {normalized_status.value}"
                )

            updated = current.evolved(
                status=normalized_status,
                failure_reason=failure_reason,
            )
            self._members[
                normalized_name
            ] = updated

            return updated

    def is_active(
        self,
        name: object,
    ) -> bool:
        """判断成员是否存在且尚未终止。"""

        member = self.get(name)

        return (
            member.status
            not in TERMINAL_TEAMMATE_STATUSES
        )

    def render_list(self) -> str:
        """
        生成适合 list_teammates 工具返回的文本。

        不包含完整 prompt。
        """

        members = self.list_all()

        if not members:
            return "当前没有已注册的 Teammate"

        lines = ["当前 Teammate："]

        for member in members:
            failure = (
                " failure="
                f"{member.failure_reason}"
                if member.failure_reason
                else ""
            )

            lines.append(
                f"- {member.name}: "
                f"role={member.role}, "
                f"status={member.status.value}, "
                f"revision={member.revision}"
                f"{failure}"
            )

        return "\n".join(lines)
