"""Cron 工具权限和 Tool Executor 依赖注入测试。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from coding_agent.cron import CronScheduler, FileCronStore
from coding_agent.cron.tools import CronToolAdapter
from coding_agent.permissions import (
    PermissionDecision,
    evaluate_tool_call,
)
from coding_agent.tool_executor import execute_tool_with_hooks

FIXED_NOW = datetime(2026, 8, 24, 0, 0, tzinfo=UTC)


def create_adapter(tmp_path: Path) -> CronToolAdapter:
    """创建一次测试全程共享的 Cron Adapter。"""

    return CronToolAdapter(
        scheduler=CronScheduler(
            FileCronStore(tmp_path / ".cron")
        ),
        clock=lambda: FIXED_NOW,
    )


def approve(
    _tool_name: str,
    _tool_input: dict[str, Any],
    _reason: str,
) -> bool:
    """测试中的显式批准回调。"""

    return True


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("schedule_cron", PermissionDecision.ASK),
        ("cancel_cron", PermissionDecision.ASK),
        ("list_crons", PermissionDecision.ALLOW),
    ],
)
def test_cron_tools_have_explicit_permission_policy(
    tool_name: str,
    expected: PermissionDecision,
) -> None:
    """创建和取消需要审批，列表只读自动允许。"""

    result = evaluate_tool_call(
        tool_name,
        {
            "cron": "0 9 * * *",
            "prompt": "运行测试",
            "job_id": "cron_1234abcd",
        },
    )

    assert result.decision is expected


def test_schedule_cron_is_blocked_without_approval(
    tmp_path: Path,
) -> None:
    """没有交互审批回调时不能创建未来自动执行。"""

    adapter = create_adapter(tmp_path)

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_schedule_denied",
        tool_name="schedule_cron",
        tool_input={
            "cron": "0 9 * * *",
            "prompt": "运行测试",
        },
        agent_round=1,
        cron_tool_adapter=adapter,
    )

    assert is_error is True
    assert "需要人工审批" in result
    assert adapter.scheduler.list_jobs() == []


def test_executor_reuses_one_adapter_for_full_tool_lifecycle(
    tmp_path: Path,
) -> None:
    """创建、列表和取消必须操作同一个 Scheduler 状态。"""

    adapter = create_adapter(tmp_path)

    scheduled_text, scheduled_error = execute_tool_with_hooks(
        tool_call_id="call_schedule",
        tool_name="schedule_cron",
        tool_input={
            "cron": "0 9 * * *",
            "prompt": "运行完整测试",
            "durable": False,
        },
        agent_round=1,
        approval_callback=approve,
        cron_tool_adapter=adapter,
    )
    scheduled = json.loads(scheduled_text)
    job_id = scheduled["job"]["id"]

    listed_text, listed_error = execute_tool_with_hooks(
        tool_call_id="call_list",
        tool_name="list_crons",
        tool_input={},
        agent_round=2,
        cron_tool_adapter=adapter,
    )
    listed = json.loads(listed_text)

    cancelled_text, cancelled_error = execute_tool_with_hooks(
        tool_call_id="call_cancel",
        tool_name="cancel_cron",
        tool_input={"job_id": job_id},
        agent_round=3,
        approval_callback=approve,
        cron_tool_adapter=adapter,
    )
    cancelled = json.loads(cancelled_text)

    assert scheduled_error is False
    assert listed_error is False
    assert listed["count"] == 1
    assert listed["jobs"][0]["id"] == job_id
    assert cancelled_error is False
    assert cancelled["status"] == "cancelled"
    assert adapter.scheduler.list_jobs() == []


def test_registered_handler_reports_missing_adapter() -> None:
    """Harness 未注入依赖时返回工具错误，而不是未知工具。"""

    result, is_error = execute_tool_with_hooks(
        tool_call_id="call_list_without_adapter",
        tool_name="list_crons",
        tool_input={},
        agent_round=1,
    )

    assert is_error is True
    assert result == "CronToolAdapter 尚未初始化"
