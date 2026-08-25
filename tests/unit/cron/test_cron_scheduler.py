"""CronScheduler 的投递、恢复、确认和取消边界测试。"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from coding_agent.cron import (
    CronDelivery,
    CronJobRevisionConflictError,
    CronScheduler,
    CronValidationError,
    FileCronStore,
)

BASE_TIME = datetime(2026, 8, 24, 0, 0, tzinfo=UTC)
DUE_TIME = datetime(2026, 8, 24, 1, 0, tzinfo=UTC)
ACK_TIME = datetime(2026, 8, 24, 1, 1, tzinfo=UTC)


def create_scheduler(tmp_path: Path) -> CronScheduler:
    """创建使用临时持久化目录的 Scheduler。"""

    return CronScheduler(FileCronStore(tmp_path / ".cron"))


def create_job(
    scheduler: CronScheduler,
    *,
    durable: bool = True,
    recurring: bool = True,
    prompt: str = "运行项目测试",
):
    """创建每天上海时间 09:00 触发的计划。"""

    return scheduler.create_job(
        expression="0 9 * * *",
        prompt=prompt,
        timezone="Asia/Shanghai",
        now=BASE_TIME,
        durable=durable,
        recurring=recurring,
    )


def poll_and_take(
    scheduler: CronScheduler,
) -> CronDelivery:
    """轮询并取出唯一一条到期投递。"""

    assert scheduler.poll(moment=DUE_TIME) == 1
    deliveries = scheduler.take_pending()
    assert len(deliveries) == 1
    return deliveries[0]


def test_scheduler_requires_file_cron_store() -> None:
    """Scheduler 不接受未实现既定契约的任意对象。"""

    with pytest.raises(TypeError, match="FileCronStore"):
        CronScheduler(object())  # type: ignore[arg-type]


def test_create_job_separates_durable_and_session_storage(
    tmp_path: Path,
) -> None:
    """持久计划写磁盘，会话计划只存在当前 Scheduler。"""

    scheduler = create_scheduler(tmp_path)
    durable_job = create_job(scheduler, durable=True)
    session_job = create_job(scheduler, durable=False)

    assert scheduler.durable_store.exists(durable_job.job_id)
    assert not scheduler.durable_store.exists(session_job.job_id)
    assert scheduler.get_job(
        durable_job.job_id,
        durable=True,
    ) == durable_job
    assert scheduler.get_job(
        session_job.job_id,
        durable=False,
    ) == session_job
    assert {job.job_id for job in scheduler.list_jobs()} == {
        durable_job.job_id,
        session_job.job_id,
    }


def test_poll_before_due_does_not_create_delivery(
    tmp_path: Path,
) -> None:
    """尚未到期的任务不能提前进入主 Agent。"""

    scheduler = create_scheduler(tmp_path)
    job = create_job(scheduler)

    assert scheduler.poll(moment=BASE_TIME) == 0
    assert scheduler.pending_delivery_count == 0
    assert scheduler.tracked_delivery_count == 0
    assert scheduler.durable_store.load(job.job_id).revision == 1


@pytest.mark.parametrize("durable", [True, False])
def test_poll_persists_pending_before_enqueueing(
    tmp_path: Path,
    durable: bool,
) -> None:
    """到期状态先更新为 pending，再产生稳定投递快照。"""

    scheduler = create_scheduler(tmp_path)
    job = create_job(scheduler, durable=durable)

    assert scheduler.poll(moment=DUE_TIME) == 1
    current = scheduler.get_job(job.job_id, durable=durable)

    assert current.pending_delivery is True
    assert current.revision == 2
    assert scheduler.pending_delivery_count == 1
    assert scheduler.tracked_delivery_count == 1

    delivery = scheduler.take_pending()[0]
    assert delivery == CronDelivery.from_pending_job(current)


def test_repeated_poll_and_restore_do_not_duplicate_delivery(
    tmp_path: Path,
) -> None:
    """排队中、处理中和恢复中的同一 revision 都只能出现一次。"""

    scheduler = create_scheduler(tmp_path)
    create_job(scheduler)

    assert scheduler.poll(moment=DUE_TIME) == 1
    assert scheduler.poll(moment=ACK_TIME) == 0

    delivery = scheduler.take_pending()[0]
    assert scheduler.poll(moment=ACK_TIME) == 0
    assert scheduler.pending_delivery_count == 0

    scheduler.restore_pending([delivery])
    scheduler.restore_pending([delivery])

    assert scheduler.pending_delivery_count == 1
    assert scheduler.take_pending() == [delivery]


def test_restore_rejects_untracked_delivery(
    tmp_path: Path,
) -> None:
    """其他 Scheduler 或伪造的投递不能注入当前队列。"""

    scheduler = create_scheduler(tmp_path)
    foreign = CronDelivery(
        job_id="cron_1234abcd",
        prompt="伪造任务",
        scheduled_for="2026-08-24T01:00:00+00:00",
        durable=True,
        revision=2,
    )

    with pytest.raises(CronValidationError, match="不能恢复"):
        scheduler.restore_pending([foreign])


def test_restart_recovers_durable_pending_delivery(
    tmp_path: Path,
) -> None:
    """进程在 pending 落盘后崩溃，重启仍能重新投递。"""

    first = create_scheduler(tmp_path)
    job = create_job(first, durable=True)
    assert first.poll(moment=DUE_TIME) == 1

    restarted = CronScheduler(first.durable_store)

    assert restarted.poll(moment=ACK_TIME) == 1
    delivery = restarted.take_pending()[0]
    assert delivery.job_id == job.job_id
    assert delivery.revision == 2


def test_restart_does_not_recover_session_job(
    tmp_path: Path,
) -> None:
    """durable=false 明确只保证当前进程会话。"""

    first = create_scheduler(tmp_path)
    create_job(first, durable=False)

    restarted = CronScheduler(first.durable_store)

    assert restarted.list_jobs() == []
    assert restarted.poll(moment=DUE_TIME) == 0


def test_poll_does_not_enqueue_when_pending_persistence_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """落盘失败时不能产生只有内存知道的幽灵投递。"""

    scheduler = create_scheduler(tmp_path)
    job = create_job(scheduler)

    def fail_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("模拟 pending 持久化失败")

    monkeypatch.setattr(
        scheduler.durable_store,
        "replace",
        fail_replace,
    )

    with pytest.raises(OSError, match="pending 持久化失败"):
        scheduler.poll(moment=DUE_TIME)

    assert scheduler.pending_delivery_count == 0
    assert scheduler.tracked_delivery_count == 0
    assert scheduler.durable_store.load(job.job_id).revision == 1


@pytest.mark.parametrize("durable", [True, False])
def test_acknowledge_recurring_job_advances_schedule(
    tmp_path: Path,
    durable: bool,
) -> None:
    """周期任务成功进入 Agent 后推进到下一周期。"""

    scheduler = create_scheduler(tmp_path)
    job = create_job(scheduler, durable=durable)
    delivery = poll_and_take(scheduler)

    next_job = scheduler.acknowledge(delivery, moment=ACK_TIME)

    assert next_job is not None
    assert next_job.job_id == job.job_id
    assert next_job.pending_delivery is False
    assert next_job.next_run_at == "2026-08-25T01:00:00+00:00"
    assert next_job.revision == 3
    assert scheduler.tracked_delivery_count == 0


@pytest.mark.parametrize("durable", [True, False])
def test_acknowledge_one_shot_job_deletes_it(
    tmp_path: Path,
    durable: bool,
) -> None:
    """单次任务成功进入 Agent 后彻底退出调度集合。"""

    scheduler = create_scheduler(tmp_path)
    job = create_job(
        scheduler,
        durable=durable,
        recurring=False,
    )
    delivery = poll_and_take(scheduler)

    assert scheduler.acknowledge(delivery, moment=ACK_TIME) is None
    assert scheduler.tracked_delivery_count == 0
    assert all(item.job_id != job.job_id for item in scheduler.list_jobs())


def test_acknowledge_rejects_stale_revision(
    tmp_path: Path,
) -> None:
    """投递取走后状态若被其他写者更新，旧 ACK 不能覆盖新状态。"""

    scheduler = create_scheduler(tmp_path)
    create_job(scheduler)
    delivery = poll_and_take(scheduler)
    current = scheduler.durable_store.load(delivery.job_id)
    externally_updated = replace(
        current,
        prompt="由其他写者更新",
        revision=current.revision + 1,
        updated_at="2026-08-24T01:00:30+00:00",
    )
    scheduler.durable_store.replace(
        externally_updated,
        expected_revision=current.revision,
    )

    with pytest.raises(
        CronJobRevisionConflictError,
        match="已经过期",
    ):
        scheduler.acknowledge(delivery, moment=ACK_TIME)

    assert scheduler.tracked_delivery_count == 1


def test_acknowledge_rejects_tampered_delivery_payload(
    tmp_path: Path,
) -> None:
    """同一 ID/revision 也不能篡改 prompt 后冒充原始投递。"""

    scheduler = create_scheduler(tmp_path)
    create_job(scheduler)
    delivery = poll_and_take(scheduler)
    tampered = replace(delivery, prompt="被篡改的任务")

    with pytest.raises(CronValidationError, match="不一致"):
        scheduler.acknowledge(tampered, moment=ACK_TIME)

    assert scheduler.tracked_delivery_count == 1


def test_acknowledge_persistence_failure_can_be_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACK 落盘失败时保留跟踪状态，使 Harness 可以重试投递。"""

    scheduler = create_scheduler(tmp_path)
    create_job(scheduler)
    delivery = poll_and_take(scheduler)

    def fail_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("模拟 ACK 持久化失败")

    monkeypatch.setattr(
        scheduler.durable_store,
        "replace",
        fail_replace,
    )

    with pytest.raises(OSError, match="ACK 持久化失败"):
        scheduler.acknowledge(delivery, moment=ACK_TIME)

    assert scheduler.tracked_delivery_count == 1
    scheduler.restore_pending([delivery])
    assert scheduler.take_pending() == [delivery]


@pytest.mark.parametrize("durable", [True, False])
def test_cancel_removes_job_and_queued_delivery(
    tmp_path: Path,
    durable: bool,
) -> None:
    """取消任务时同步清理排队和跟踪状态。"""

    scheduler = create_scheduler(tmp_path)
    job = create_job(scheduler, durable=durable)
    assert scheduler.poll(moment=DUE_TIME) == 1

    removed = scheduler.cancel_job(job.job_id, durable=durable)

    assert removed.job_id == job.job_id
    assert scheduler.pending_delivery_count == 0
    assert scheduler.tracked_delivery_count == 0
    assert all(item.job_id != job.job_id for item in scheduler.list_jobs())
