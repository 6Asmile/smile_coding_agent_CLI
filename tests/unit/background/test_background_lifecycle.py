"""后台 Job 与 Agent Loop 停止门禁的离线测试。"""

from __future__ import annotations

from threading import Event, Thread
from time import monotonic

import pytest

from coding_agent.background import (
    BackgroundJob,
    BackgroundManager,
    BackgroundRunResult,
)
from coding_agent.background.lifecycle import (
    BackgroundStopStatus,
    format_unfinished_background_jobs,
    inject_available_background_notifications,
    settle_background_jobs_before_stop,
)


class ImmediateRunner:
    """立即返回固定成功结果的测试 Runner。"""

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        del program, arguments, timeout_seconds
        return BackgroundRunResult.completed(
            output="background completed",
        )


class BlockingRunner:
    """由测试显式控制结束时机的 Runner。"""

    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        del program, arguments, timeout_seconds
        self.started.set()

        if not self.release.wait(timeout=2):
            raise TimeoutError("测试没有及时释放后台 Runner")

        return BackgroundRunResult.completed(
            output="released",
        )


def create_manager(
    runner: object,
    *,
    job_id: str = "bg_1234abcd",
) -> BackgroundManager:
    """创建使用确定性 Job ID 的测试 Manager。"""

    return BackgroundManager(
        runner=runner,  # type: ignore[arg-type]
        job_id_factory=lambda: job_id,
    )


def submit_test_job(
    manager: BackgroundManager,
) -> BackgroundJob:
    """提交一条通用后台测试任务。"""

    return manager.submit(
        source_tool_call_id="call_background_lifecycle",
        agent_name="main-agent",
        program="pytest",
        arguments=("-q",),
        timeout_seconds=30,
    )


def test_settle_returns_clear_when_no_jobs_exist() -> None:
    """没有 Job 时应立即允许 Agent 结束。"""

    messages: list[dict[str, object]] = []
    manager = create_manager(ImmediateRunner())

    outcome = settle_background_jobs_before_stop(
        messages=messages,  # type: ignore[arg-type]
        manager=manager,
        timeout_seconds=0,
    )

    assert outcome.status == BackgroundStopStatus.CLEAR
    assert outcome.should_continue_agent is False
    assert outcome.injected_jobs == ()
    assert outcome.running_jobs == ()
    assert messages == []


def test_existing_notification_is_injected_before_stop() -> None:
    """已经完成的 Job 应作为独立用户观察结果注入上下文。"""

    messages: list[dict[str, object]] = []
    manager = create_manager(ImmediateRunner())
    submitted = submit_test_job(manager)
    manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    outcome = settle_background_jobs_before_stop(
        messages=messages,  # type: ignore[arg-type]
        manager=manager,
        timeout_seconds=0,
    )

    assert (
        outcome.status
        == BackgroundStopStatus.NOTIFICATIONS_INJECTED
    )
    assert outcome.should_continue_agent is True
    assert len(outcome.injected_jobs) == 1
    assert outcome.running_jobs == ()
    assert len(messages) == 1
    assert messages[0]["role"] == "user"

    content = messages[0]["content"]
    assert isinstance(content, list)
    notification_text = content[0]["text"]
    assert "<task_notification>" in notification_text
    assert submitted.job_id in notification_text


def test_settle_waits_for_running_job_and_injects_result() -> None:
    """模型准备结束时，门禁应等待运行中的 Job 发布终态。"""

    runner = BlockingRunner()
    manager = create_manager(runner)
    submitted = submit_test_job(manager)
    assert runner.started.wait(timeout=1)

    releaser = Thread(
        target=lambda: runner.release.set(),
        name="background-test-releaser",
    )
    releaser.start()

    messages: list[dict[str, object]] = []
    outcome = settle_background_jobs_before_stop(
        messages=messages,  # type: ignore[arg-type]
        manager=manager,
        timeout_seconds=1,
    )
    releaser.join(timeout=1)

    assert (
        outcome.status
        == BackgroundStopStatus.NOTIFICATIONS_INJECTED
    )
    assert outcome.running_jobs == ()
    assert outcome.injected_jobs[0].job_id == submitted.job_id
    assert "released" in str(messages)


def test_settle_timeout_reports_still_running_job() -> None:
    """等待预算耗尽时必须返回未知状态，不能伪造完成。"""

    runner = BlockingRunner()
    manager = create_manager(runner)
    submitted = submit_test_job(manager)
    assert runner.started.wait(timeout=1)

    messages: list[dict[str, object]] = []
    started_at = monotonic()

    try:
        outcome = settle_background_jobs_before_stop(
            messages=messages,  # type: ignore[arg-type]
            manager=manager,
            timeout_seconds=0.02,
        )
    finally:
        runner.release.set()

    elapsed_seconds = monotonic() - started_at
    manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    assert outcome.status == BackgroundStopStatus.WAIT_TIMED_OUT
    assert outcome.should_continue_agent is False
    assert outcome.injected_jobs == ()
    assert outcome.running_jobs[0].job_id == submitted.job_id
    assert elapsed_seconds < 0.5
    assert messages == []


def test_unfinished_warning_contains_auditable_job_details() -> None:
    """未知状态警告应包含 Job、命令、超时和禁止性结论。"""

    running_job = BackgroundJob.start(
        job_id="bg_deadbeef",
        source_tool_call_id="call_warning",
        agent_name="main-agent",
        program="pytest",
        arguments=("tests/unit", "-q"),
        timeout_seconds=30,
    )

    warning = format_unfinished_background_jobs(
        (running_job,)
    )

    assert "bg_deadbeef" in warning
    assert '"pytest"' in warning
    assert '"tests/unit"' in warning
    assert "status=running" in warning
    assert "timeout=30s" in warning
    assert "不能声称" in warning
    assert "已经通过" in warning


def test_notification_can_only_be_injected_once() -> None:
    """同一终态通知不能在后续 Agent 轮次重复出现。"""

    messages: list[dict[str, object]] = []
    manager = create_manager(ImmediateRunner())
    submitted = submit_test_job(manager)
    manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    first = inject_available_background_notifications(
        messages=messages,  # type: ignore[arg-type]
        manager=manager,
    )
    second = inject_available_background_notifications(
        messages=messages,  # type: ignore[arg-type]
        manager=manager,
    )

    assert len(first) == 1
    assert second == ()
    assert len(messages) == 1


@pytest.mark.parametrize(
    "timeout_seconds",
    [-1, True, "1", object()],
)
def test_settle_rejects_invalid_timeout(
    timeout_seconds: object,
) -> None:
    """停止门禁必须拒绝非法总等待预算。"""

    manager = create_manager(ImmediateRunner())

    with pytest.raises(ValueError, match="timeout_seconds"):
        settle_background_jobs_before_stop(
            messages=[],
            manager=manager,
            timeout_seconds=timeout_seconds,  # type: ignore[arg-type]
        )


def test_empty_unfinished_warning_is_rejected() -> None:
    """没有未完成 Job 时不应生成误导性警告。"""

    with pytest.raises(ValueError, match="jobs 不能为空"):
        format_unfinished_background_jobs(())
