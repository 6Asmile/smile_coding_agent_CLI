"""CronRuntime 的锁、投递恢复和线程生命周期测试。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread

import pytest

from coding_agent.cron import CronScheduler, FileCronStore
from coding_agent.cron.runtime import (
    CronRuntime,
    format_scheduled_prompt,
    validate_runtime_interval,
)
from coding_agent.cron.scheduler import CronDelivery

BASE_TIME = datetime(2026, 8, 24, 0, 0, tzinfo=UTC)
DUE_TIME = datetime(2026, 8, 24, 1, 0, tzinfo=UTC)
ACK_TIME = datetime(2026, 8, 24, 1, 1, tzinfo=UTC)


def create_scheduler(tmp_path: Path) -> CronScheduler:
    """创建隔离的 CronScheduler。"""

    return CronScheduler(FileCronStore(tmp_path / ".cron"))


def create_due_job(
    scheduler: CronScheduler,
    *,
    prompt: str = "运行测试",
    recurring: bool = True,
) -> None:
    """创建并轮询一条已经到期的会话任务。"""

    scheduler.create_job(
        expression="0 9 * * *",
        prompt=prompt,
        timezone="Asia/Shanghai",
        now=BASE_TIME,
        recurring=recurring,
        durable=False,
    )
    assert scheduler.poll(moment=DUE_TIME) == 1


def test_format_scheduled_prompt_includes_trusted_metadata() -> None:
    """Runtime 注入真实投递身份，同时保留原始业务 prompt。"""

    delivery = CronDelivery(
        job_id="cron_1234abcd",
        prompt="检查项目测试结果",
        scheduled_for="2026-08-24T01:00:00+00:00",
        durable=True,
        revision=2,
    )

    prompt = format_scheduled_prompt(delivery)

    assert "<scheduled_task>" in prompt
    assert "job_id: cron_1234abcd" in prompt
    assert "scheduled_for: 2026-08-24T01:00:00+00:00" in prompt
    assert "durable: true" in prompt
    assert "revision: 2" in prompt
    assert prompt.endswith("检查项目测试结果")


@pytest.mark.parametrize("value", [True, "1", 0, 0.001, 61])
def test_runtime_interval_rejects_invalid_values(
    value: object,
) -> None:
    """线程间隔必须是有限范围内的真实数值。"""

    with pytest.raises((TypeError, ValueError)):
        validate_runtime_interval(
            value,
            field_name="interval",
        )


def test_poll_once_uses_injected_clock(
    tmp_path: Path,
) -> None:
    """轮询时间由 Harness 注入，测试不依赖真实时钟。"""

    scheduler = create_scheduler(tmp_path)
    scheduler.create_job(
        expression="0 9 * * *",
        prompt="运行测试",
        timezone="Asia/Shanghai",
        now=BASE_TIME,
        durable=False,
    )
    runtime = CronRuntime(
        scheduler=scheduler,
        scheduled_turn=lambda prompt: prompt,
        clock=lambda: DUE_TIME,
    )

    assert runtime.poll_once() == 1
    assert scheduler.pending_delivery_count == 1


def test_deliver_once_acknowledges_successful_turn(
    tmp_path: Path,
) -> None:
    """scheduled turn 正常返回后才推进 recurring 计划。"""

    scheduler = create_scheduler(tmp_path)
    create_due_job(scheduler)
    received: list[str] = []
    runtime = CronRuntime(
        scheduler=scheduler,
        scheduled_turn=lambda prompt: (
            received.append(prompt) or "完成"
        ),
        clock=lambda: ACK_TIME,
    )

    assert runtime.deliver_once() == 1

    job = scheduler.list_jobs()[0]
    assert len(received) == 1
    assert received[0].endswith("运行测试")
    assert job.pending_delivery is False
    assert job.revision == 3
    assert scheduler.tracked_delivery_count == 0


def test_failed_turn_restores_delivery(
    tmp_path: Path,
) -> None:
    """Agent 异常时不 ACK，并把原 Delivery 恢复到队列。"""

    scheduler = create_scheduler(tmp_path)
    create_due_job(scheduler)

    def fail_turn(_prompt: str) -> str:
        raise RuntimeError("模拟 Agent 失败")

    runtime = CronRuntime(
        scheduler=scheduler,
        scheduled_turn=fail_turn,
        clock=lambda: ACK_TIME,
    )

    with pytest.raises(RuntimeError, match="模拟 Agent 失败"):
        runtime.deliver_once()

    job = scheduler.list_jobs()[0]
    assert job.pending_delivery is True
    assert job.revision == 2
    assert scheduler.pending_delivery_count == 1
    assert scheduler.tracked_delivery_count == 1


def test_batch_failure_only_restores_unfinished_deliveries(
    tmp_path: Path,
) -> None:
    """批次中前一任务已 ACK 时，后续失败不能让它重复入队。"""

    scheduler = create_scheduler(tmp_path)
    create_due_job(scheduler, prompt="任务一")
    create_due_job(scheduler, prompt="任务二")
    calls = 0

    def fail_second(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("第二条失败")
        return "第一条完成"

    runtime = CronRuntime(
        scheduler=scheduler,
        scheduled_turn=fail_second,
        clock=lambda: ACK_TIME,
    )

    with pytest.raises(RuntimeError, match="第二条失败"):
        runtime.deliver_once()

    jobs = scheduler.list_jobs()
    assert calls == 2
    assert sum(job.revision == 3 for job in jobs) == 1
    assert sum(job.revision == 2 for job in jobs) == 1
    assert scheduler.pending_delivery_count == 1
    assert scheduler.tracked_delivery_count == 1


def test_agent_lock_prevents_scheduled_turn_during_user_turn(
    tmp_path: Path,
) -> None:
    """用户任务持锁期间，Cron 投递立即返回而不是抢占会话。"""

    scheduler = create_scheduler(tmp_path)
    create_due_job(scheduler)
    user_started = Event()
    release_user = Event()
    scheduled_calls: list[str] = []

    runtime = CronRuntime(
        scheduler=scheduler,
        scheduled_turn=lambda prompt: (
            scheduled_calls.append(prompt) or "完成"
        ),
        clock=lambda: ACK_TIME,
    )

    def long_user_turn(_prompt: str) -> str:
        user_started.set()
        assert release_user.wait(timeout=2)
        return "用户任务完成"

    thread = Thread(
        target=lambda: runtime.run_user_turn(
            long_user_turn,
            "用户任务",
        )
    )
    thread.start()
    assert user_started.wait(timeout=2)

    assert runtime.deliver_once() == 0
    assert scheduled_calls == []
    assert scheduler.pending_delivery_count == 1

    release_user.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_runtime_threads_start_once_and_stop_cleanly(
    tmp_path: Path,
) -> None:
    """重复启动保持幂等，停止会唤醒两个 Event.wait。"""

    runtime = CronRuntime(
        scheduler=create_scheduler(tmp_path),
        scheduled_turn=lambda prompt: prompt,
        poll_interval_seconds=0.01,
        delivery_interval_seconds=0.01,
    )

    runtime.start()
    runtime.start()
    assert runtime.is_running

    runtime.stop(timeout_seconds=1)
    assert not runtime.is_running

    # 已停止 Runtime 再次 stop 也应保持安全。
    runtime.stop(timeout_seconds=1)


def test_delivery_thread_survives_single_turn_failure(
    tmp_path: Path,
) -> None:
    """一次 scheduled turn 失败只上报，不永久杀死 worker。"""

    scheduler = create_scheduler(tmp_path)
    create_due_job(scheduler)
    reported = Event()
    errors: list[tuple[str, str]] = []

    def fail_turn(_prompt: str) -> str:
        raise RuntimeError("在线程中失败")

    def report(source: str, error: Exception) -> None:
        errors.append((source, str(error)))
        reported.set()

    runtime = CronRuntime(
        scheduler=scheduler,
        scheduled_turn=fail_turn,
        clock=lambda: ACK_TIME,
        error_reporter=report,
        poll_interval_seconds=0.05,
        delivery_interval_seconds=0.01,
    )

    runtime.start()
    assert reported.wait(timeout=2)
    assert runtime.is_running
    runtime.stop(timeout_seconds=1)

    assert errors
    assert errors[0] == (
        "delivery",
        "在线程中失败",
    )
