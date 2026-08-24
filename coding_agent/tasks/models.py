"""任务记录及其持久化契约。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from coding_agent.tasks.errors import TaskValidationError

TASK_SCHEMA_VERSION = 2
TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")
WORKTREE_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$")
MAX_TASK_SUBJECT_CHARS = 200
MAX_TASK_DESCRIPTION_CHARS = 4000
MAX_TASK_OWNER_CHARS = 100
MAX_TASK_DEPENDENCIES = 50


class TaskStatus(StrEnum):
    """S10 使用的最小任务状态机。"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


def utc_now_text() -> str:
    """返回可排序、带时区的 UTC 时间文本。"""

    return datetime.now(UTC).isoformat()


def validate_task_id(task_id: object) -> str:
    """验证并返回规范化任务 ID。"""

    if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
        raise TaskValidationError(f"任务 ID 非法：{task_id!r}")

    return task_id


def _validate_non_empty_text(
    value: object,
    *,
    field_name: str,
    max_chars: int,
) -> str:
    if not isinstance(value, str):
        raise TaskValidationError(f"{field_name} 必须是字符串")

    normalized = value.strip()
    if not normalized:
        raise TaskValidationError(f"{field_name}不能为空")
    if len(normalized) > max_chars:
        raise TaskValidationError(f"{field_name}不能超过 {max_chars} 个字符")

    return normalized


def validate_subject(subject: object) -> str:
    """验证任务标题。"""

    return _validate_non_empty_text(
        subject,
        field_name="任务标题",
        max_chars=MAX_TASK_SUBJECT_CHARS,
    )


def validate_description(description: object) -> str:
    """验证任务描述；描述允许为空。"""

    if not isinstance(description, str):
        raise TaskValidationError("任务描述必须是字符串")

    normalized = description.strip()
    if len(normalized) > MAX_TASK_DESCRIPTION_CHARS:
        raise TaskValidationError(
            f"任务描述不能超过 {MAX_TASK_DESCRIPTION_CHARS} 个字符"
        )
    return normalized


def validate_owner(owner: object) -> str | None:
    """验证任务所有者。"""

    if owner is None:
        return None
    if not isinstance(owner, str):
        raise TaskValidationError("任务 owner 必须是字符串或 null")

    normalized = owner.strip()
    if not normalized:
        raise TaskValidationError("任务 owner 不能为空字符串")
    if len(normalized) > MAX_TASK_OWNER_CHARS:
        raise TaskValidationError(
            f"任务 owner 不能超过 {MAX_TASK_OWNER_CHARS} 个字符"
        )
    return normalized


def validate_worktree_name(worktree: object) -> str | None:
    """验证任务绑定的 Git Worktree 名称。"""

    if worktree is None:
        return None
    if not isinstance(worktree, str):
        raise TaskValidationError("任务 worktree 必须是字符串或 null")

    normalized = worktree.strip()
    if not WORKTREE_NAME_PATTERN.fullmatch(normalized):
        raise TaskValidationError(
            "任务 worktree 只能包含字母、数字、点、下划线和连字符，"
            "长度为 1 到 100 个字符"
        )
    if normalized in {".", ".."} or ".." in normalized:
        raise TaskValidationError("任务 worktree 不能包含路径穿越片段")
    return normalized


def validate_timestamp(value: object, *, field_name: str) -> str:
    """校验持久化时间戳可以被解析且包含时区。"""

    if not isinstance(value, str):
        raise TaskValidationError(f"{field_name} 必须是字符串")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise TaskValidationError(f"{field_name} 不是合法 ISO 时间") from error
    if parsed.tzinfo is None:
        raise TaskValidationError(f"{field_name} 必须包含时区")
    return value


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """一条可跨进程恢复的任务记录。"""

    task_id: str
    subject: str
    description: str
    status: TaskStatus
    owner: str | None
    worktree: str | None
    blocked_by: tuple[str, ...]
    revision: int
    created_at: str
    updated_at: str
    schema_version: int = TASK_SCHEMA_VERSION

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        subject: str,
        description: str = "",
    ) -> TaskRecord:
        """创建一条初始 pending 任务。"""

        now = utc_now_text()
        return cls(
            task_id=validate_task_id(task_id),
            subject=validate_subject(subject),
            description=validate_description(description),
            status=TaskStatus.PENDING,
            owner=None,
            worktree=None,
            blocked_by=(),
            revision=1,
            created_at=now,
            updated_at=now,
        )

    @classmethod
    def from_dict(cls, payload: object) -> TaskRecord:
        """从严格的 JSON 对象恢复任务记录。"""

        if not isinstance(payload, dict):
            raise TaskValidationError("任务文件顶层必须是 JSON 对象")

        base_fields = {
            "schema_version",
            "id",
            "subject",
            "description",
            "status",
            "owner",
            "blockedBy",
            "revision",
            "created_at",
            "updated_at",
        }
        schema_version = payload.get("schema_version")
        if schema_version == 1:
            expected_fields = base_fields
        elif schema_version == TASK_SCHEMA_VERSION:
            expected_fields = {*base_fields, "worktree"}
        else:
            raise TaskValidationError(
                f"不支持的任务 schema_version：{schema_version!r}"
            )
        actual_fields = set(payload)
        missing = expected_fields - actual_fields
        unknown = actual_fields - expected_fields
        if missing:
            raise TaskValidationError(
                "任务记录缺少字段：" + ", ".join(sorted(missing))
            )
        if unknown:
            raise TaskValidationError(
                "任务记录包含未知字段：" + ", ".join(sorted(unknown))
            )

        raw_dependencies = payload["blockedBy"]
        if not isinstance(raw_dependencies, list):
            raise TaskValidationError("blockedBy 必须是任务 ID 数组")
        if len(raw_dependencies) > MAX_TASK_DEPENDENCIES:
            raise TaskValidationError(
                f"任务依赖不能超过 {MAX_TASK_DEPENDENCIES} 个"
            )

        dependencies = tuple(validate_task_id(item) for item in raw_dependencies)
        if len(set(dependencies)) != len(dependencies):
            raise TaskValidationError("blockedBy 不能包含重复任务 ID")

        try:
            status = TaskStatus(payload["status"])
        except (TypeError, ValueError) as error:
            raise TaskValidationError(f"任务状态非法：{payload['status']!r}") from error

        revision = payload["revision"]
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
            raise TaskValidationError("任务 revision 必须是大于等于 1 的整数")

        return cls(
            task_id=validate_task_id(payload["id"]),
            subject=validate_subject(payload["subject"]),
            description=validate_description(payload["description"]),
            status=status,
            owner=validate_owner(payload["owner"]),
            worktree=validate_worktree_name(payload.get("worktree")),
            blocked_by=dependencies,
            revision=revision,
            created_at=validate_timestamp(payload["created_at"], field_name="created_at"),
            updated_at=validate_timestamp(payload["updated_at"], field_name="updated_at"),
        )

    def to_dict(self) -> dict[str, Any]:
        """转换为稳定的持久化 JSON 结构。"""

        return {
            "schema_version": self.schema_version,
            "id": self.task_id,
            "subject": self.subject,
            "description": self.description,
            "status": self.status.value,
            "owner": self.owner,
            "worktree": self.worktree,
            "blockedBy": list(self.blocked_by),
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def evolved(
        self,
        *,
        status: TaskStatus | None = None,
        owner: str | None | object = ...,
        worktree: str | None | object = ...,
        blocked_by: tuple[str, ...] | None = None,
    ) -> TaskRecord:
        """返回 revision 递增的新记录，不原地修改旧对象。"""

        next_owner = self.owner if owner is ... else validate_owner(owner)
        next_worktree = (
            self.worktree
            if worktree is ...
            else validate_worktree_name(worktree)
        )
        next_dependencies = self.blocked_by if blocked_by is None else blocked_by

        return TaskRecord.from_dict(
            {
                **self.to_dict(),
                "status": (status or self.status).value,
                "owner": next_owner,
                "worktree": next_worktree,
                "blockedBy": list(next_dependencies),
                "revision": self.revision + 1,
                "updated_at": utc_now_text(),
            }
        )
