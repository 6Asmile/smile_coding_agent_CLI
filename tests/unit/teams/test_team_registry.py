"""TeamRegistry 成员生命周期和并发测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from coding_agent.teams.errors import (
    TeamMemberNotFoundError,
    TeamStateError,
    TeamValidationError,
)
from coding_agent.teams.registry import (
    TeammateStatus,
    TeamRegistry,
)


def test_register_creates_starting_member() -> None:
    """注册只占用身份，线程启动由 Runtime 负责。"""

    registry = TeamRegistry()

    member = registry.register(
        name="worker-1",
        role="代码调查员",
        prompt="只读调查项目结构",
    )

    assert member.status is TeammateStatus.STARTING
    assert member.revision == 1
    assert registry.get("worker-1") == member
    assert registry.is_active("worker-1") is True


@pytest.mark.parametrize(
    "name",
    ["lead", "agent"],
)
def test_reserved_names_are_rejected(
    name: str,
) -> None:
    """普通队友不能占用 Harness 保留身份。"""

    registry = TeamRegistry()

    with pytest.raises(
        TeamValidationError,
        match="保留身份",
    ):
        registry.register(
            name=name,
            role="角色",
            prompt="提示词",
        )


def test_duplicate_name_cannot_overwrite_identity() -> None:
    """同名成员不能覆盖旧上下文或旧 Mailbox 身份。"""

    registry = TeamRegistry()
    first = registry.register(
        name="worker-1",
        role="调查员",
        prompt="旧提示词",
    )

    with pytest.raises(
        TeamStateError,
        match="已经存在",
    ):
        registry.register(
            name="worker-1",
            role="修改员",
            prompt="新提示词",
        )

    assert registry.get("worker-1") == first


def test_members_are_listed_in_stable_name_order() -> None:
    """稳定顺序避免工具结果随注册时序漂移。"""

    registry = TeamRegistry()

    for name in ["worker-c", "worker-a", "worker-b"]:
        registry.register(
            name=name,
            role="调查员",
            prompt="调查代码",
        )

    assert [
        member.name
        for member in registry.list_all()
    ] == [
        "worker-a",
        "worker-b",
        "worker-c",
    ]


def test_prompt_is_hidden_from_default_observation() -> None:
    """list_teammates 不应把完整系统提示词塞回上下文。"""

    registry = TeamRegistry()
    member = registry.register(
        name="worker-1",
        role="调查员",
        prompt="这是一段不应默认暴露的完整提示词",
    )

    assert "prompt" not in member.to_dict()
    assert member.to_dict(
        include_prompt=True
    )["prompt"] == member.prompt
    assert member.prompt not in registry.render_list()


def test_valid_lifecycle_transitions_increment_revision() -> None:
    """合法生命周期每次产生新的不可变快照。"""

    registry = TeamRegistry()
    registry.register(
        name="worker-1",
        role="实现者",
        prompt="完成任务",
    )

    working = registry.transition(
        name="worker-1",
        next_status="working",
    )
    waiting = registry.transition(
        name="worker-1",
        next_status="waiting_approval",
    )
    resumed = registry.transition(
        name="worker-1",
        next_status="working",
    )
    idle = registry.transition(
        name="worker-1",
        next_status="idle",
    )
    stopping = registry.transition(
        name="worker-1",
        next_status="stopping",
    )
    stopped = registry.transition(
        name="worker-1",
        next_status="stopped",
    )

    assert [
        item.revision
        for item in (
            working,
            waiting,
            resumed,
            idle,
            stopping,
            stopped,
        )
    ] == [2, 3, 4, 5, 6, 7]
    assert stopped.status is TeammateStatus.STOPPED
    assert registry.is_active("worker-1") is False


def test_same_status_transition_is_idempotent() -> None:
    """重复事件不会制造无意义 revision。"""

    registry = TeamRegistry()
    starting = registry.register(
        name="worker-1",
        role="实现者",
        prompt="完成任务",
    )

    repeated = registry.transition(
        name="worker-1",
        next_status="starting",
    )

    assert repeated is starting
    assert repeated.revision == 1


def test_terminal_member_cannot_be_revived() -> None:
    """STOPPED 是终态，不能重新伪装成工作中。"""

    registry = TeamRegistry()
    registry.register(
        name="worker-1",
        role="实现者",
        prompt="完成任务",
    )
    registry.transition(
        name="worker-1",
        next_status="stopping",
    )
    registry.transition(
        name="worker-1",
        next_status="stopped",
    )

    with pytest.raises(
        TeamStateError,
        match="非法 Teammate 状态转换",
    ):
        registry.transition(
            name="worker-1",
            next_status="working",
        )


def test_failed_requires_reason_and_is_terminal() -> None:
    """失败状态保留原因，且不会自动复活。"""

    registry = TeamRegistry()
    registry.register(
        name="worker-1",
        role="实现者",
        prompt="完成任务",
    )

    with pytest.raises(TeamValidationError):
        registry.transition(
            name="worker-1",
            next_status="failed",
        )

    failed = registry.transition(
        name="worker-1",
        next_status="failed",
        failure_reason="模型服务不可用",
    )
    repeated = registry.transition(
        name="worker-1",
        next_status="failed",
        failure_reason="模型服务不可用",
    )

    assert repeated is failed
    assert failed.failure_reason == "模型服务不可用"
    assert registry.list_active() == []

    with pytest.raises(TeamStateError):
        registry.transition(
            name="worker-1",
            next_status="failed",
            failure_reason="另一个错误",
        )

    with pytest.raises(TeamStateError):
        registry.transition(
            name="worker-1",
            next_status="working",
        )


def test_non_failed_status_rejects_failure_reason() -> None:
    """失败原因不能附着在健康状态上。"""

    registry = TeamRegistry()
    registry.register(
        name="worker-1",
        role="实现者",
        prompt="完成任务",
    )

    with pytest.raises(TeamValidationError):
        registry.transition(
            name="worker-1",
            next_status="working",
            failure_reason="不应存在",
        )


def test_unknown_member_raises_domain_error() -> None:
    """未知成员不是空状态，而是明确领域错误。"""

    registry = TeamRegistry()

    with pytest.raises(TeamMemberNotFoundError):
        registry.get("worker-1")


def test_concurrent_duplicate_registration_has_one_winner() -> None:
    """多个启动请求竞争同一身份时只能注册一次。"""

    registry = TeamRegistry()

    def register_once(_: int) -> str:
        try:
            registry.register(
                name="worker-1",
                role="实现者",
                prompt="完成任务",
            )
        except TeamStateError:
            return "rejected"
        return "registered"

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:
        results = list(
            executor.map(
                register_once,
                range(20),
            )
        )

    assert results.count("registered") == 1
    assert results.count("rejected") == 19
    assert len(registry.list_all()) == 1


def test_concurrent_idempotent_transition_is_stable() -> None:
    """重复的启动完成事件只产生一次真实状态变化。"""

    registry = TeamRegistry()
    registry.register(
        name="worker-1",
        role="实现者",
        prompt="完成任务",
    )

    def mark_working(_: int) -> int:
        return registry.transition(
            name="worker-1",
            next_status="working",
        ).revision

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:
        revisions = list(
            executor.map(
                mark_working,
                range(20),
            )
        )

    assert set(revisions) == {2}
    assert registry.get("worker-1").revision == 2
