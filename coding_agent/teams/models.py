"""Agent Team 消息信封及其持久化契约。"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from coding_agent.tasks.errors import TaskValidationError
from coding_agent.tasks.models import validate_task_id
from coding_agent.teams.errors import (
    TeamValidationError,
)

TEAM_MESSAGE_SCHEMA_VERSION = 1

# 消息 ID 和请求 ID 都由 Harness 生成。
#
# message_id 用于消息去重和审计；
# request_id 用于匹配计划审批、关机请求等控制协议。
MESSAGE_ID_PATTERN = re.compile(
    r"^msg_[0-9a-f]{16}$"
)
REQUEST_ID_PATTERN = re.compile(
    r"^req_[0-9a-f]{16}$"
)

# Agent 名称未来会参与：
#
# - Mailbox 文件名；
# - Team Registry 索引；
# - Task owner；
# - 日志和审计字段。
#
# 因此名称不允许包含路径分隔符、空白字符或特殊字符。
AGENT_NAME_PATTERN = re.compile(
    r"^[a-z][a-z0-9_-]{0,63}$"
)

MAX_TEAM_MESSAGE_CONTENT_CHARS = 20_000


class TeamMessageKind(StrEnum):
    """
    团队消息的稳定类型集合。

    普通协作、任务结果和控制协议使用不同类型，
    不能依靠模型从自然语言中猜测消息用途。
    """

    # 普通 Agent 间通信。
    DIRECT = "direct"

    # 一项任务的实际产出。
    RESULT = "result"

    # Teammate 运行失败；Lead 不得把它当作正常任务结果。
    FAILURE = "failure"

    # 队友已经释放当前任务，可以继续接活。
    IDLE_NOTIFICATION = "idle_notification"

    # 请求队友平滑停止。
    SHUTDOWN_REQUEST = "shutdown_request"

    # 队友确认或拒绝停止请求。
    SHUTDOWN_RESPONSE = "shutdown_response"

    # Lead 要求队友先提交执行计划。
    PLAN_REQUEST = "plan_request"

    # 队友提交结构化或文本计划。
    PLAN_SUBMISSION = "plan_submission"

    # Lead 批准或拒绝队友计划。
    PLAN_RESPONSE = "plan_response"


def team_utc_now_text() -> str:
    """返回带 UTC 时区、可排序的 ISO 时间文本。"""

    return datetime.now(UTC).isoformat()


def validate_message_id(
    message_id: object,
) -> str:
    """验证 Harness 生成的消息 ID。"""

    if (
        not isinstance(message_id, str)
        or not MESSAGE_ID_PATTERN.fullmatch(
            message_id
        )
    ):
        raise TeamValidationError(
            f"团队消息 ID 非法：{message_id!r}"
        )

    return message_id


def validate_request_id(
    request_id: object,
) -> str | None:
    """
    验证可选控制协议请求 ID。

    普通消息和任务结果可以没有 request_id；
    计划审批和关机握手将在 Protocol 层强制要求它。
    """

    if request_id is None:
        return None

    if (
        not isinstance(request_id, str)
        or not REQUEST_ID_PATTERN.fullmatch(
            request_id
        )
    ):
        raise TeamValidationError(
            "团队协议 request_id 非法："
            f"{request_id!r}"
        )

    return request_id


def validate_agent_name(
    name: object,
    *,
    field_name: str,
) -> str:
    """验证 Lead 或 Teammate 的稳定名称。"""

    if (
        not isinstance(name, str)
        or not AGENT_NAME_PATTERN.fullmatch(name)
    ):
        raise TeamValidationError(
            f"{field_name} 必须匹配 "
            r"^[a-z][a-z0-9_-]{0,63}$"
        )

    return name


def validate_message_kind(
    kind: object,
) -> TeamMessageKind:
    """把外部值转换为受支持的消息类型。"""

    try:
        return TeamMessageKind(kind)
    except (TypeError, ValueError) as error:
        raise TeamValidationError(
            f"团队消息类型非法：{kind!r}"
        ) from error


def validate_message_content(
    content: object,
) -> str:
    """验证消息正文。"""

    if not isinstance(content, str):
        raise TeamValidationError(
            "团队消息 content 必须是字符串"
        )

    normalized = content.strip()

    if not normalized:
        raise TeamValidationError(
            "团队消息 content 不能为空"
        )

    if (
        len(normalized)
        > MAX_TEAM_MESSAGE_CONTENT_CHARS
    ):
        raise TeamValidationError(
            "团队消息 content 不能超过 "
            f"{MAX_TEAM_MESSAGE_CONTENT_CHARS} "
            "个字符"
        )

    return normalized


def validate_optional_task_id(
    task_id: object,
) -> str | None:
    """验证消息可选关联的 Task ID。"""

    if task_id is None:
        return None

    try:
        return validate_task_id(task_id)
    except TaskValidationError as error:
        # Task 模块的验证异常属于底层领域异常。
        #
        # Team 对外只暴露自己的异常边界，
        # 同时使用 from 保留原始错误链。
        raise TeamValidationError(
            f"团队消息 task_id 非法：{task_id!r}"
        ) from error


def validate_created_at(
    created_at: object,
) -> str:
    """验证消息创建时间为带时区的 ISO 时间。"""

    if not isinstance(created_at, str):
        raise TeamValidationError(
            "团队消息 created_at 必须是字符串"
        )

    try:
        parsed = datetime.fromisoformat(
            created_at
        )
    except ValueError as error:
        raise TeamValidationError(
            "团队消息 created_at "
            "不是合法 ISO 时间"
        ) from error

    if parsed.tzinfo is None:
        raise TeamValidationError(
            "团队消息 created_at 必须包含时区"
        )

    return created_at


@dataclass(frozen=True, slots=True)
class TeamMessage:
    """
    一条不可变的 Agent Team 消息。

    MessageBus 只负责保存和投递这个信封，
    不负责解释计划审批或关机协议的状态。
    """

    message_id: str
    kind: TeamMessageKind
    sender: str
    recipient: str
    content: str
    request_id: str | None
    task_id: str | None
    created_at: str
    schema_version: int = (
        TEAM_MESSAGE_SCHEMA_VERSION
    )

    @classmethod
    def create(
        cls,
        *,
        kind: TeamMessageKind | str,
        sender: str,
        recipient: str,
        content: str,
        request_id: str | None = None,
        task_id: str | None = None,
    ) -> TeamMessage:
        """创建一条新的 Team Message。"""

        return cls(
            message_id=(
                f"msg_{secrets.token_hex(8)}"
            ),
            kind=validate_message_kind(kind),
            sender=validate_agent_name(
                sender,
                field_name="消息发送者",
            ),
            recipient=validate_agent_name(
                recipient,
                field_name="消息接收者",
            ),
            content=validate_message_content(
                content
            ),
            request_id=validate_request_id(
                request_id
            ),
            task_id=validate_optional_task_id(
                task_id
            ),
            created_at=team_utc_now_text(),
        )

    @classmethod
    def from_dict(
        cls,
        payload: object,
    ) -> TeamMessage:
        """从严格 JSON 对象恢复 Team Message。"""

        if not isinstance(payload, dict):
            raise TeamValidationError(
                "团队消息必须是 JSON 对象"
            )

        expected_fields = {
            "schema_version",
            "id",
            "type",
            "from",
            "to",
            "content",
            "request_id",
            "task_id",
            "created_at",
        }
        actual_fields = set(payload)

        missing = expected_fields - actual_fields
        unknown = actual_fields - expected_fields

        if missing:
            raise TeamValidationError(
                "团队消息缺少字段："
                + ", ".join(sorted(missing))
            )

        if unknown:
            raise TeamValidationError(
                "团队消息包含未知字段："
                + ", ".join(sorted(unknown))
            )

        if (
            payload["schema_version"]
            != TEAM_MESSAGE_SCHEMA_VERSION
        ):
            raise TeamValidationError(
                "不支持的团队消息 "
                "schema_version："
                f"{payload['schema_version']!r}"
            )

        return cls(
            message_id=validate_message_id(
                payload["id"]
            ),
            kind=validate_message_kind(
                payload["type"]
            ),
            sender=validate_agent_name(
                payload["from"],
                field_name="消息发送者",
            ),
            recipient=validate_agent_name(
                payload["to"],
                field_name="消息接收者",
            ),
            content=validate_message_content(
                payload["content"]
            ),
            request_id=validate_request_id(
                payload["request_id"]
            ),
            task_id=validate_optional_task_id(
                payload["task_id"]
            ),
            created_at=validate_created_at(
                payload["created_at"]
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """转换为稳定、可持久化的 JSON 对象。"""

        return {
            "schema_version": (
                self.schema_version
            ),
            "id": self.message_id,
            "type": self.kind.value,
            "from": self.sender,
            "to": self.recipient,
            "content": self.content,
            "request_id": self.request_id,
            "task_id": self.task_id,
            "created_at": self.created_at,
        }
