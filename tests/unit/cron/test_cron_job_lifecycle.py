"""CronJob 到期、待投递与确认状态转换测试。"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from coding_agent.cron import (
    CronJob,
    CronValidationError,
)


def create_daily_job(
    *,
    recurring: bool = True,
) -> CronJob:
    """创建上海时间每天 09:00 触发的测试计划。"""

    return CronJob.create(
        job_id="cron_1234abcd",
        expression="0 9 * * *",
        prompt="运行项目测试",
        timezone="Asia/Shanghai",
        now=datetime(2026, 8, 24, 0, 0, tzinfo=UTC),
        recurring=recurring,
    )


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (datetime(2026, 8, 24, 0, 59, 59, tzinfo=UTC), False),
        (datetime(2026, 8, 24, 1, 0, 0, tzinfo=UTC), True),
        (datetime(2026, 8, 24, 1, 5, 0, tzinfo=UTC), True),
    ],
)
def test_is_due_compares_absolute_utc_time(
    moment: datetime,
    expected: bool,
) -> None:
    """到期前为假，到期瞬间和到期后为真。"""

    assert create_daily_job().is_due(moment) is expected


def test_is_due_rejects_naive_datetime() -> None:
    """调度判断不能依赖服务器隐式本地时区。"""

    naive = datetime(2026, 8, 24, 1, 0, tzinfo=UTC).replace(
        tzinfo=None
    )

    with pytest.raises(CronValidationError, match="明确时区"):
        create_daily_job().is_due(naive)


def test_mark_due_creates_pending_snapshot() -> None:
    """到期后先持久化待投递状态，不提前推进下一时间。"""

    job = create_daily_job()
    due_moment = datetime(2026, 8, 24, 1, 0, tzinfo=UTC)

    pending = job.mark_due(moment=due_moment)

    assert pending is not job
    assert pending.pending_delivery is True
    assert pending.next_run_at == job.next_run_at
    assert pending.last_fired_at == job.next_run_at
    assert pending.revision == 2
    assert pending.updated_at == "2026-08-24T01:00:00+00:00"
    assert job.pending_delivery is False


def test_mark_due_uses_scheduled_time_when_polling_is_late() -> None:
    """last_fired_at 表示计划周期，而非迟到的轮询时间。"""

    job = create_daily_job()
    late_poll = datetime(2026, 8, 24, 1, 7, tzinfo=UTC)

    pending = job.mark_due(moment=late_poll)

    assert pending.last_fired_at == "2026-08-24T01:00:00+00:00"
    assert pending.updated_at == "2026-08-24T01:07:00+00:00"


def test_mark_due_rejects_early_transition() -> None:
    """计划尚未到期时不能进入待投递状态。"""

    with pytest.raises(CronValidationError, match="尚未到达"):
        create_daily_job().mark_due(
            moment=datetime(2026, 8, 24, 0, 59, tzinfo=UTC)
        )


def test_mark_due_rejects_duplicate_pending_transition() -> None:
    """同一计划周期只能进入一次待投递状态。"""

    pending = create_daily_job().mark_due(
        moment=datetime(2026, 8, 24, 1, 0, tzinfo=UTC)
    )

    with pytest.raises(CronValidationError, match="已经处于"):
        pending.mark_due(
            moment=datetime(2026, 8, 24, 1, 1, tzinfo=UTC)
        )


def test_pending_job_is_not_due_again() -> None:
    """等待 ACK 的计划不能被 Scheduler 重复扫描为到期。"""

    pending = create_daily_job().mark_due(
        moment=datetime(2026, 8, 24, 1, 0, tzinfo=UTC)
    )

    assert not pending.is_due(
        datetime(2026, 8, 24, 2, 0, tzinfo=UTC)
    )


def test_transition_time_cannot_move_backwards() -> None:
    """新 revision 的更新时间不能早于旧状态。"""

    job = create_daily_job()

    with pytest.raises(CronValidationError, match="updated_at"):
        job.mark_due(
            moment=datetime(2026, 8, 23, 23, 59, tzinfo=UTC)
        )


def test_acknowledge_recurring_job_calculates_next_run() -> None:
    """周期任务 ACK 后重新进入等待状态并推进下一时间。"""

    pending = create_daily_job().mark_due(
        moment=datetime(2026, 8, 24, 1, 5, tzinfo=UTC)
    )

    scheduled = pending.acknowledge_delivery(
        moment=datetime(2026, 8, 24, 1, 6, tzinfo=UTC)
    )

    assert scheduled is not None
    assert scheduled.pending_delivery is False
    assert scheduled.last_fired_at == "2026-08-24T01:00:00+00:00"
    assert scheduled.next_run_at == "2026-08-25T01:00:00+00:00"
    assert scheduled.revision == 3
    assert scheduled.updated_at == "2026-08-24T01:06:00+00:00"


def test_acknowledge_one_shot_job_returns_no_next_state() -> None:
    """单次任务 ACK 后应由 Service 删除，而不是继续调度。"""

    pending = create_daily_job(recurring=False).mark_due(
        moment=datetime(2026, 8, 24, 1, 0, tzinfo=UTC)
    )

    result = pending.acknowledge_delivery(
        moment=datetime(2026, 8, 24, 1, 1, tzinfo=UTC)
    )

    assert result is None


def test_acknowledge_rejects_non_pending_job() -> None:
    """没有待投递事件时不能凭空确认。"""

    with pytest.raises(CronValidationError, match="没有等待确认"):
        create_daily_job().acknowledge_delivery(
            moment=datetime(2026, 8, 24, 1, 1, tzinfo=UTC)
        )


def test_acknowledge_time_cannot_precede_mark_due_time() -> None:
    """ACK 时间不能早于进入 pending 状态的时间。"""

    pending = create_daily_job().mark_due(
        moment=datetime(2026, 8, 24, 1, 5, tzinfo=UTC)
    )

    with pytest.raises(CronValidationError, match="updated_at"):
        pending.acknowledge_delivery(
            moment=datetime(2026, 8, 24, 1, 4, tzinfo=UTC)
        )


def test_acknowledge_skips_missed_hourly_runs() -> None:
    """长时间停机后从实际 ACK 时间寻找未来周期，不回放全部历史。"""

    job = CronJob.create(
        job_id="cron_1234abcd",
        expression="0 * * * *",
        prompt="检查项目状态",
        timezone="Asia/Shanghai",
        now=datetime(2026, 8, 24, 0, 0, tzinfo=UTC),
    )
    pending = job.mark_due(
        moment=datetime(2026, 8, 24, 13, 20, tzinfo=UTC)
    )

    scheduled = pending.acknowledge_delivery(
        moment=datetime(2026, 8, 24, 13, 21, tzinfo=UTC)
    )

    assert scheduled is not None
    assert scheduled.last_fired_at == "2026-08-24T01:00:00+00:00"
    assert scheduled.next_run_at == "2026-08-24T14:00:00+00:00"


def test_pending_json_round_trip_can_continue_to_ack() -> None:
    """进程重启恢复 pending 状态后仍能完成确认转换。"""

    pending = create_daily_job().mark_due(
        moment=datetime(2026, 8, 24, 1, 0, tzinfo=UTC)
    )
    encoded = json.dumps(pending.to_dict())
    restored = CronJob.from_dict(json.loads(encoded))

    scheduled = restored.acknowledge_delivery(
        moment=datetime(2026, 8, 24, 1, 1, tzinfo=UTC)
    )

    assert scheduled is not None
    assert scheduled.revision == 3
    assert scheduled.pending_delivery is False
