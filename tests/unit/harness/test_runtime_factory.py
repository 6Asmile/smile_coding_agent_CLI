"""S15 根任务 Runtime Factory 的单元测试。"""

from types import SimpleNamespace
from typing import cast

from coding_agent.background import BackgroundManager
from coding_agent.cron.tools import CronToolAdapter
from coding_agent.harness import create_agent_runtime_context
from coding_agent.hooks import (
    HookEvent,
    HookRegistry,
    ToolCallContext,
    create_default_hook_registry,
)
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.planning import PlanReminderTracker, PlanStore
from coding_agent.skills import SkillLoader
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.service import TaskService
from coding_agent.teams.coordinator import TeamCoordinator


def fake_cron_tool_adapter() -> CronToolAdapter:
    """Factory 测试只验证依赖所有权，不需要启动真实 Cron Runtime。"""

    return cast(CronToolAdapter, object())


def test_factory_assembles_one_root_runtime(tmp_path) -> None:
    """Factory 应完整组装一次根任务需要的状态和外部依赖。"""

    cron_adapter = fake_cron_tool_adapter()
    hook_registry = create_default_hook_registry()

    runtime = create_agent_runtime_context(
        "请检查当前工作区",
        cron_tool_adapter=cron_adapter,
        memory_root=tmp_path / ".memory",
        task_root=tmp_path / ".tasks",
        hook_registry=hook_registry,
    )

    assert runtime.cron_tool_adapter is cron_adapter
    assert runtime.hook_registry is hook_registry
    assert runtime.team_coordinator is None
    assert isinstance(runtime.memory_store, FileMemoryStore)
    assert isinstance(runtime.skill_loader, SkillLoader)
    assert isinstance(runtime.plan_store, PlanStore)
    assert isinstance(runtime.task_service, TaskService)
    assert isinstance(runtime.background_manager, BackgroundManager)
    assert isinstance(
        runtime.plan_reminder_tracker,
        PlanReminderTracker,
    )
    assert runtime.messages == [
        {
            "role": "user",
            "content": "请检查当前工作区",
        }
    ]
    assert runtime.team_wait_timed_out is False


def test_factory_isolates_mutable_root_task_state(tmp_path) -> None:
    """两个根任务不能共享 MCP、计划、后台通知或消息状态。"""

    cron_adapter = fake_cron_tool_adapter()

    first = create_agent_runtime_context(
        "第一个任务",
        cron_tool_adapter=cron_adapter,
        memory_root=tmp_path / ".memory",
        task_root=tmp_path / ".tasks",
    )
    second = create_agent_runtime_context(
        "第二个任务",
        cron_tool_adapter=cron_adapter,
        memory_root=tmp_path / ".memory",
        task_root=tmp_path / ".tasks",
    )

    # 应用级依赖允许复用。
    assert first.cron_tool_adapter is second.cron_tool_adapter

    # 根任务级可变状态必须相互隔离。
    assert first.hook_registry is not second.hook_registry
    assert first.mcp_registry is not second.mcp_registry
    assert first.plan_store is not second.plan_store
    assert first.background_manager is not second.background_manager
    assert first.plan_reminder_tracker is not second.plan_reminder_tracker
    assert first.explorer_delegator is not second.explorer_delegator
    assert first.messages is not second.messages


def test_factory_reuses_team_task_service(tmp_path) -> None:
    """启用 Team 时，Lead 和 Teammate 必须看到同一个 TaskService。"""

    shared_task_service = TaskService(FileTaskStore(tmp_path / "team-tasks"))
    team_coordinator = cast(
        TeamCoordinator,
        SimpleNamespace(task_service=shared_task_service),
    )

    runtime = create_agent_runtime_context(
        "执行团队任务",
        cron_tool_adapter=fake_cron_tool_adapter(),
        memory_root=tmp_path / ".memory",
        task_root=tmp_path / "unused-root-tasks",
        team_coordinator=team_coordinator,
    )

    assert runtime.team_coordinator is team_coordinator
    assert runtime.task_service is shared_task_service


def test_injected_hook_registry_cannot_remove_permission_boundary(tmp_path) -> None:
    """扩展 Hook 可以注入，但不能借此绕过宿主的写入审批。"""

    custom_registry = HookRegistry()
    runtime = create_agent_runtime_context(
        "只读检查",
        cron_tool_adapter=fake_cron_tool_adapter(),
        memory_root=tmp_path / ".memory",
        task_root=tmp_path / ".tasks",
        hook_registry=custom_registry,
    )

    result = runtime.hook_registry.trigger(
        HookEvent.PRE_TOOL_USE,
        ToolCallContext(
            tool_call_id="call-write",
            tool_name="write_file",
            tool_input={"path": "note.md", "content": "x"},
            agent_round=1,
        ),
    )

    assert runtime.hook_registry is custom_registry
    assert result.blocked is True
    assert "需要人工审批" in result.reason


def test_factory_deep_copies_session_messages(tmp_path) -> None:
    """会话历史进入根任务后必须复制，避免当前任务反向污染已提交会话。"""

    session_messages = [
        {"role": "user", "content": "第一轮"},
        {"role": "assistant", "content": "第一轮答案"},
        {"role": "user", "content": "第二轮"},
    ]
    runtime = create_agent_runtime_context(
        "第二轮",
        cron_tool_adapter=fake_cron_tool_adapter(),
        memory_root=tmp_path / ".memory",
        task_root=tmp_path / ".tasks",
        initial_messages=session_messages,
    )

    runtime.messages.append({"role": "assistant", "content": "临时响应"})

    assert len(session_messages) == 3
    assert runtime.messages[-1]["content"] == "临时响应"
