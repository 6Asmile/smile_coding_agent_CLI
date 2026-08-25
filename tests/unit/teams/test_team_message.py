"""Agent Team 消息信封测试。"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from coding_agent.tasks.errors import TaskValidationError
from coding_agent.teams.errors import TeamValidationError
from coding_agent.teams.models import (
    MAX_TEAM_MESSAGE_CONTENT_CHARS,
    TeamMessage,
    TeamMessageKind,
)


def test_create_message_can_round_trip_through_json() -> None:
    """合法消息可稳定序列化并恢复。"""

    message = TeamMessage.create(
        kind=TeamMessageKind.RESULT,
        sender="worker-1",
        recipient="lead",
        content="任务调查完成",
        request_id="req_0123456789abcdef",
        task_id="task_01234567",
    )

    payload = message.to_dict()
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
    )
    restored = TeamMessage.from_dict(
        json.loads(encoded)
    )

    assert restored == message
    assert message.kind is TeamMessageKind.RESULT
    assert message.message_id.startswith("msg_")
    assert datetime.fromisoformat(
        message.created_at
    ).tzinfo is not None


def test_new_messages_receive_unique_ids() -> None:
    """两条新消息不能共享同一个审计 ID。"""

    first = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="检查配置模块",
    )
    second = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="检查测试模块",
    )

    assert first.message_id != second.message_id


def test_message_is_immutable() -> None:
    """已投递消息不能在内存中被静默改写。"""

    message = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="保持原始内容",
    )

    with pytest.raises(FrozenInstanceError):
        message.content = "被修改"  # type: ignore[misc]


@pytest.mark.parametrize(
    "name",
    [
        "../lead",
        "Worker",
        "worker 1",
        "worker/1",
        "",
    ],
)
def test_invalid_agent_names_are_rejected(
    name: str,
) -> None:
    """Agent 名称不能逃逸 Mailbox 路径或破坏索引。"""

    with pytest.raises(TeamValidationError):
        TeamMessage.create(
            kind="direct",
            sender=name,
            recipient="lead",
            content="消息",
        )


def test_unknown_and_missing_fields_are_rejected() -> None:
    """持久化消息采用严格 Schema，禁止静默忽略字段。"""

    payload = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="消息",
    ).to_dict()

    missing = dict(payload)
    del missing["content"]

    unknown = {
        **payload,
        "unexpected": True,
    }

    with pytest.raises(
        TeamValidationError,
        match="缺少字段",
    ):
        TeamMessage.from_dict(missing)

    with pytest.raises(
        TeamValidationError,
        match="未知字段",
    ):
        TeamMessage.from_dict(unknown)


def test_invalid_message_and_request_ids_are_rejected() -> None:
    """模型不能伪造任意格式的运行时标识。"""

    payload = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="消息",
    ).to_dict()

    invalid_message_id = {
        **payload,
        "id": "message-1",
    }
    invalid_request_id = {
        **payload,
        "request_id": "request-1",
    }

    with pytest.raises(TeamValidationError):
        TeamMessage.from_dict(invalid_message_id)

    with pytest.raises(TeamValidationError):
        TeamMessage.from_dict(invalid_request_id)


def test_invalid_task_id_keeps_original_error_chain() -> None:
    """Team 对外统一异常，同时保留 Task 根因。"""

    with pytest.raises(
        TeamValidationError,
    ) as captured:
        TeamMessage.create(
            kind="result",
            sender="worker-1",
            recipient="lead",
            content="完成",
            task_id="not-a-task-id",
        )

    assert isinstance(
        captured.value.__cause__,
        TaskValidationError,
    )


def test_naive_timestamp_is_rejected() -> None:
    """跨线程持久化时间必须明确时区。"""

    payload = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="消息",
    ).to_dict()
    payload["created_at"] = (
        "2026-08-24T12:00:00"
    )

    with pytest.raises(
        TeamValidationError,
        match="必须包含时区",
    ):
        TeamMessage.from_dict(payload)


def test_unsupported_schema_version_is_rejected() -> None:
    """未知版本不能被当前代码猜测性解析。"""

    payload = TeamMessage.create(
        kind="direct",
        sender="lead",
        recipient="worker-1",
        content="消息",
    ).to_dict()
    payload["schema_version"] = 2

    with pytest.raises(
        TeamValidationError,
        match="schema_version",
    ):
        TeamMessage.from_dict(payload)


def test_empty_and_oversized_content_are_rejected() -> None:
    """消息正文不能为空，也不能无限膨胀上下文。"""

    with pytest.raises(TeamValidationError):
        TeamMessage.create(
            kind="direct",
            sender="lead",
            recipient="worker-1",
            content="   ",
        )

    with pytest.raises(TeamValidationError):
        TeamMessage.create(
            kind="direct",
            sender="lead",
            recipient="worker-1",
            content=(
                "x"
                * (
                    MAX_TEAM_MESSAGE_CONTENT_CHARS
                    + 1
                )
            ),
        )
