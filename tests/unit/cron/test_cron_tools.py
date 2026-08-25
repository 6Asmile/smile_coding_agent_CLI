"""CronToolAdapter 的模型参数适配和结果协议测试。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from coding_agent.cron import (
    CronScheduler,
    CronValidationError,
    FileCronStore,
)
from coding_agent.cron.tools import CronToolAdapter

FIXED_NOW = datetime(2026, 8, 24, 0, 0, tzinfo=UTC)


def create_adapter(tmp_path: Path) -> CronToolAdapter:
    """创建具有固定测试时钟的 Adapter。"""

    scheduler = CronScheduler(
        FileCronStore(tmp_path / ".cron")
    )
    return CronToolAdapter(
        scheduler=scheduler,
        clock=lambda: FIXED_NOW,
    )


def test_adapter_requires_scheduler_and_callable_clock(
    tmp_path: Path,
) -> None:
    """Harness 注入的 Scheduler 和时钟必须满足明确契约。"""

    with pytest.raises(TypeError, match="CronScheduler"):
        CronToolAdapter(object())  # type: ignore[arg-type]

    scheduler = CronScheduler(
        FileCronStore(tmp_path / ".cron")
    )
    with pytest.raises(TypeError, match="clock"):
        CronToolAdapter(
            scheduler,
            clock=object(),  # type: ignore[arg-type]
        )


def test_schedule_uses_injected_clock_and_defaults(
    tmp_path: Path,
) -> None:
    """模型不提交当前时间，缺省值由可信 Harness 决定。"""

    adapter = create_adapter(tmp_path)

    rendered = adapter.schedule(
        {
            "cron": "0 9 * * *",
            "prompt": "运行完整测试",
        }
    )
    payload = json.loads(rendered)
    job = payload["job"]

    assert payload["status"] == "scheduled"
    assert job["cron"] == "0 9 * * *"
    assert job["prompt"] == "运行完整测试"
    assert job["timezone"] == "Asia/Shanghai"
    assert job["recurring"] is True
    assert job["durable"] is True
    assert job["next_run_at"] == "2026-08-24T01:00:00+00:00"
    assert "schema_version" not in job


def test_schedule_preserves_explicit_session_one_shot_options(
    tmp_path: Path,
) -> None:
    """工具参数可以明确创建只在当前进程存在的单次任务。"""

    adapter = create_adapter(tmp_path)

    payload = json.loads(
        adapter.schedule(
            {
                "cron": "30 10 * * *",
                "prompt": "生成临时摘要",
                "timezone": "Asia/Tokyo",
                "recurring": False,
                "durable": False,
            }
        )
    )

    assert payload["job"]["recurring"] is False
    assert payload["job"]["durable"] is False
    assert payload["job"]["timezone"] == "Asia/Tokyo"
    assert not adapter.scheduler.durable_store.exists(
        payload["job"]["id"]
    )


def test_schedule_reuses_domain_validation(
    tmp_path: Path,
) -> None:
    """Adapter 不复制 Cron 表达式校验，而是保留领域错误。"""

    adapter = create_adapter(tmp_path)

    with pytest.raises(CronValidationError):
        adapter.schedule(
            {
                "cron": "not a cron",
                "prompt": "不会创建",
            }
        )


def test_list_jobs_returns_stable_structured_json(
    tmp_path: Path,
) -> None:
    """列表同时包含 durable 和 session 计划。"""

    adapter = create_adapter(tmp_path)
    first = json.loads(
        adapter.schedule(
            {
                "cron": "0 9 * * *",
                "prompt": "持久任务",
            }
        )
    )
    second = json.loads(
        adapter.schedule(
            {
                "cron": "0 10 * * *",
                "prompt": "会话任务",
                "durable": False,
            }
        )
    )

    payload = json.loads(adapter.list_jobs({}))

    assert payload["status"] == "ok"
    assert payload["count"] == 2
    assert {job["id"] for job in payload["jobs"]} == {
        first["job"]["id"],
        second["job"]["id"],
    }


def test_list_jobs_rejects_unknown_parameters(
    tmp_path: Path,
) -> None:
    """绕过 JSON Schema 的内部调用也不能夹带参数。"""

    adapter = create_adapter(tmp_path)

    with pytest.raises(ValueError, match="不接受任何参数"):
        adapter.list_jobs({"unexpected": True})


@pytest.mark.parametrize("durable", [True, False])
def test_cancel_resolves_storage_type_from_job_id(
    tmp_path: Path,
    durable: bool,
) -> None:
    """模型只需知道 Job ID，不需要记住内部存储类型。"""

    adapter = create_adapter(tmp_path)
    scheduled = json.loads(
        adapter.schedule(
            {
                "cron": "0 9 * * *",
                "prompt": "待取消任务",
                "durable": durable,
            }
        )
    )
    job_id = scheduled["job"]["id"]

    cancelled = json.loads(
        adapter.cancel({"job_id": job_id})
    )

    assert cancelled["status"] == "cancelled"
    assert cancelled["job"]["id"] == job_id
    assert json.loads(adapter.list_jobs({}))["count"] == 0


def test_cancel_rejects_missing_job(
    tmp_path: Path,
) -> None:
    """不存在任务不能伪装成取消成功。"""

    adapter = create_adapter(tmp_path)

    with pytest.raises(CronValidationError, match="不存在"):
        adapter.cancel({"job_id": "cron_1234abcd"})
