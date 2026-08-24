"""BackgroundManager 与 BackgroundRunner 离线测试。"""

from __future__ import annotations

from collections.abc import Iterator
from threading import Barrier, Event, Lock, Thread

import pytest

from coding_agent.background import (
    BackgroundJob,
    BackgroundJobStatus,
    BackgroundManager,
    BackgroundRunResult,
)


class FixedResultRunner:
    """每次都返回预设结果的同步 Fake Runner。"""

    def __init__(self, result: BackgroundRunResult) -> None:
        self.result = result
        self.calls: list[tuple[str, tuple[str, ...], int]] = []
        self._lock = Lock()

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        with self._lock:
            self.calls.append((program, arguments, timeout_seconds))
        return self.result


class BlockingRunner:
    """由测试控制何时结束，用于验证 submit() 不会同步阻塞。"""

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
            raise TimeoutError("测试没有及时释放 BlockingRunner")

        return BackgroundRunResult.completed(output="released")


class RaisingRunner:
    """模拟 Runner 内部出现未预期异常。"""

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        del program, arguments, timeout_seconds
        raise OSError("无法启动测试子进程")


class InvalidResultRunner:
    """模拟违反 Runner 协议、返回错误类型的实现。"""

    def run(
        self,
        *,
        program: str,
        arguments: tuple[str, ...],
        timeout_seconds: int,
    ) -> BackgroundRunResult:
        del program, arguments, timeout_seconds
        return "invalid"  # type: ignore[return-value]


def sequential_job_ids() -> Iterator[str]:
    """生成符合领域格式的确定性 Job ID。"""

    counter = 1
    while True:
        yield f"bg_{counter:08x}"
        counter += 1


def create_manager(
    runner: object,
) -> BackgroundManager:
    """创建使用确定性 ID 的 Manager。"""

    job_ids = sequential_job_ids()
    return BackgroundManager(
        runner=runner,  # type: ignore[arg-type]
        job_id_factory=lambda: next(job_ids),
    )


def submit_test_job(
    manager: BackgroundManager,
) -> BackgroundJob:
    """提交一条通用测试 Job。"""

    return manager.submit(
        source_tool_call_id="call_test_background",
        agent_name="main-agent",
        program="PYTHON",
        arguments=("-c", "print('hello')"),
        timeout_seconds=30,
    )


@pytest.mark.parametrize(
    ("result", "expected_status", "expected_exit_code"),
    [
        (
            BackgroundRunResult.completed(output="ok"),
            BackgroundJobStatus.COMPLETED,
            0,
        ),
        (
            BackgroundRunResult.process_failed(output="bad", exit_code=2),
            BackgroundJobStatus.FAILED,
            2,
        ),
        (
            BackgroundRunResult.worker_failed(output="", error="worker bad"),
            BackgroundJobStatus.FAILED,
            None,
        ),
        (
            BackgroundRunResult.timed_out_result(output="partial"),
            BackgroundJobStatus.TIMED_OUT,
            None,
        ),
    ],
    ids=["completed", "process-failed", "worker-failed", "timed-out"],
)
def test_manager_converts_runner_result_to_terminal_job(
    result: BackgroundRunResult,
    expected_status: BackgroundJobStatus,
    expected_exit_code: int | None,
) -> None:
    """Runner 的四类结果都应转换为对应 Job 终态。"""

    runner = FixedResultRunner(result)
    manager = create_manager(runner)
    submitted = submit_test_job(manager)
    finished = manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    assert finished is not None
    assert finished.status == expected_status
    assert finished.exit_code == expected_exit_code
    assert finished.output == result.output
    assert runner.calls == [
        (
            "python",
            ("-c", "print('hello')"),
            30,
        )
    ]


def test_submit_returns_while_runner_is_still_blocked() -> None:
    """submit() 只负责启动线程，不能等待 Runner 完成。"""

    runner = BlockingRunner()
    manager = create_manager(runner)

    submitted = submit_test_job(manager)

    try:
        assert runner.started.wait(timeout=1)
        current = manager.get(submitted.job_id)
        assert current is not None
        assert current.status == BackgroundJobStatus.RUNNING
        assert manager.list_running_jobs() == (current,)

        # 很短的 join 超时后 Job 仍应保持运行中。
        waiting = manager.wait_for_job(
            submitted.job_id,
            timeout_seconds=0.01,
        )
        assert waiting is not None
        assert waiting.status == BackgroundJobStatus.RUNNING
    finally:
        runner.release.set()

    finished = manager.wait_for_job(submitted.job_id, timeout_seconds=1)
    assert finished is not None
    assert finished.status == BackgroundJobStatus.COMPLETED


def test_completion_notification_is_consumed_exactly_once() -> None:
    """终态通知第一次 drain 返回，之后不得重复返回。"""

    manager = create_manager(
        FixedResultRunner(
            BackgroundRunResult.completed(output="done"),
        )
    )
    submitted = submit_test_job(manager)
    finished = manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    first_notifications = manager.drain_notifications()
    second_notifications = manager.drain_notifications()

    assert finished is not None
    assert first_notifications == (finished,)
    assert second_notifications == ()


@pytest.mark.parametrize(
    "runner",
    [RaisingRunner(), InvalidResultRunner()],
    ids=["runner-exception", "invalid-result"],
)
def test_runner_defect_is_converted_to_failed_job(runner: object) -> None:
    """Runner 边界异常不能让后台线程静默死亡。"""

    manager = create_manager(runner)
    submitted = submit_test_job(manager)
    finished = manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    assert finished is not None
    assert finished.status == BackgroundJobStatus.FAILED
    assert finished.exit_code is None
    assert finished.error is not None

    notifications = manager.drain_notifications()
    assert notifications == (finished,)


def test_multiple_jobs_receive_unique_ids_and_notifications() -> None:
    """连续提交多个 Job 时，注册表与通知不能互相覆盖。"""

    runner = FixedResultRunner(
        BackgroundRunResult.completed(output="ok"),
    )
    manager = create_manager(runner)

    submitted_jobs = [
        submit_test_job(manager)
        for _ in range(10)
    ]

    for job in submitted_jobs:
        finished = manager.wait_for_job(job.job_id, timeout_seconds=1)
        assert finished is not None
        assert finished.status == BackgroundJobStatus.COMPLETED

    all_jobs = manager.list_jobs()
    notifications = manager.drain_notifications()

    assert len(all_jobs) == 10
    assert len({job.job_id for job in all_jobs}) == 10
    assert len(notifications) == 10
    assert {job.job_id for job in notifications} == {
        job.job_id for job in submitted_jobs
    }


def test_repeated_id_factory_cannot_loop_forever() -> None:
    """错误 ID 工厂持续碰撞时，Manager 应在有限次数后失败。"""

    manager = BackgroundManager(
        runner=FixedResultRunner(
            BackgroundRunResult.completed(output="ok"),
        ),
        job_id_factory=lambda: "bg_11111111",
    )

    first = submit_test_job(manager)
    manager.wait_for_job(first.job_id, timeout_seconds=1)

    with pytest.raises(RuntimeError, match="连续 100 次"):
        submit_test_job(manager)


@pytest.mark.parametrize("timeout", [-1, True, "1"])
def test_wait_rejects_invalid_timeout(timeout: object) -> None:
    """wait_for_job() 应拒绝非法等待时间。"""

    manager = create_manager(
        FixedResultRunner(
            BackgroundRunResult.completed(output="ok"),
        )
    )

    with pytest.raises(ValueError, match="timeout_seconds"):
        manager.wait_for_job(
            "bg_00000001",
            timeout_seconds=timeout,  # type: ignore[arg-type]
        )


def test_run_result_rejects_contradictory_states() -> None:
    """Runner 结果本身也必须拒绝互相矛盾的数据。"""

    with pytest.raises(ValueError, match="超时结果不能包含 exit_code"):
        BackgroundRunResult(
            output="",
            exit_code=124,
            error="timeout",
            timed_out=True,
        )

    with pytest.raises(ValueError, match="Worker 错误不能同时包含 exit_code"):
        BackgroundRunResult(
            output="",
            exit_code=1,
            error="worker failed",
        )

    with pytest.raises(ValueError, match="必须包含 exit_code"):
        BackgroundRunResult(
            output="",
            exit_code=None,
        )


def test_existing_notification_makes_wait_return_immediately() -> None:
    """队列已有通知时，wait_for_notification() 不应再次阻塞。"""

    manager = create_manager(
        FixedResultRunner(
            BackgroundRunResult.completed(output="ready"),
        )
    )
    submitted = submit_test_job(manager)
    manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    assert manager.wait_for_notification(timeout_seconds=0) is True

    # wait 只观察谓词，不负责消费。
    notifications = manager.drain_notifications()
    assert len(notifications) == 1
    assert notifications[0].job_id == submitted.job_id


def test_waiter_is_woken_when_background_job_finishes() -> None:
    """后台 Job 发布终态时，应主动唤醒等待通知的线程。"""

    runner = BlockingRunner()
    manager = create_manager(runner)
    submitted = submit_test_job(manager)
    assert runner.started.wait(timeout=1)
    assert manager.has_running_jobs is True

    waiter_result: list[bool] = []
    waiter = Thread(
        target=lambda: waiter_result.append(
            manager.wait_for_notification(
                timeout_seconds=1,
            )
        ),
        name="test-background-waiter",
    )
    waiter.start()

    runner.release.set()
    waiter.join(timeout=2)

    assert waiter.is_alive() is False
    assert waiter_result == [True]

    finished = manager.wait_for_job(
        submitted.job_id,
        timeout_seconds=1,
    )
    assert finished is not None
    assert finished.status == BackgroundJobStatus.COMPLETED
    assert manager.has_running_jobs is False


def test_wait_timeout_returns_false_without_consuming() -> None:
    """没有完成通知时，有限等待应返回 False。"""

    runner = BlockingRunner()
    manager = create_manager(runner)
    submitted = submit_test_job(manager)

    try:
        assert runner.started.wait(timeout=1)
        assert (
            manager.wait_for_notification(
                timeout_seconds=0.02,
            )
            is False
        )
        assert manager.drain_notifications() == ()
    finally:
        runner.release.set()

    manager.wait_for_job(submitted.job_id, timeout_seconds=1)


def test_notify_all_wakes_multiple_waiters() -> None:
    """同一 Job 完成后，所有等待者都应重新检查通知谓词。"""

    runner = BlockingRunner()
    manager = create_manager(runner)
    submitted = submit_test_job(manager)
    assert runner.started.wait(timeout=1)

    waiter_count = 3
    start_barrier = Barrier(waiter_count + 1)
    results: list[bool] = []
    result_lock = Lock()

    def wait_for_result() -> None:
        start_barrier.wait(timeout=1)
        result = manager.wait_for_notification(
            timeout_seconds=1,
        )
        with result_lock:
            results.append(result)

    waiters = [
        Thread(
            target=wait_for_result,
            name=f"notification-waiter-{index}",
        )
        for index in range(waiter_count)
    ]

    for waiter in waiters:
        waiter.start()

    start_barrier.wait(timeout=1)
    runner.release.set()

    for waiter in waiters:
        waiter.join(timeout=2)

    manager.wait_for_job(submitted.job_id, timeout_seconds=1)

    assert all(not waiter.is_alive() for waiter in waiters)
    assert results == [True, True, True]
    # 多个等待者只观察同一条通知，不会复制队列元素。
    assert len(manager.drain_notifications()) == 1


@pytest.mark.parametrize(
    "timeout",
    [-1, True, "1", object()],
)
def test_notification_wait_rejects_invalid_timeout(
    timeout: object,
) -> None:
    """通知等待时间必须是非负数字或 None。"""

    manager = create_manager(
        FixedResultRunner(
            BackgroundRunResult.completed(output="ok"),
        )
    )

    with pytest.raises(ValueError, match="timeout_seconds"):
        manager.wait_for_notification(
            timeout_seconds=timeout,  # type: ignore[arg-type]
        )


def test_finished_thread_is_removed_from_registry() -> None:
    """Job 终态发布后不应长期保留已结束 Thread 对象。"""

    manager = create_manager(
        FixedResultRunner(
            BackgroundRunResult.completed(output="ok"),
        )
    )
    submitted = submit_test_job(manager)
    finished = manager.wait_for_job(
        submitted.job_id,
        timeout_seconds=1,
    )

    assert finished is not None
    assert finished.is_terminal is True
    assert manager._threads == {}
