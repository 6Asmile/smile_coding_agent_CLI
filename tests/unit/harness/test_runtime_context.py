"""S15 AgentRuntimeContext 的单元测试。"""

from typing import Any, cast

import pytest

from coding_agent.harness import AgentRuntimeContext


def create_runtime_context() -> tuple[AgentRuntimeContext, dict[str, object]]:
    """使用轻量哨兵对象构造运行时上下文，避免启动真实外部资源。"""

    dependencies = {
        "hook_registry": object(),
        "cron_tool_adapter": object(),
        "team_coordinator": object(),
        "mcp_registry": object(),
        "skill_loader": object(),
        "memory_store": object(),
        "plan_store": object(),
        "task_service": object(),
        "background_manager": object(),
        "plan_reminder_tracker": object(),
        "explorer_delegator": object(),
    }

    runtime = AgentRuntimeContext(
        **cast(Any, dependencies),
        messages=[{"role": "user", "content": "集成测试"}],
    )
    return runtime, dependencies


def test_runtime_context_preserves_injected_dependencies() -> None:
    """Context 应保存 Factory 注入的原始依赖，不应隐式复制或替换。"""

    runtime, dependencies = create_runtime_context()

    for field_name, dependency in dependencies.items():
        assert getattr(runtime, field_name) is dependency

    assert runtime.messages == [
        {"role": "user", "content": "集成测试"}
    ]


def test_team_wait_timeout_defaults_to_false_and_can_change() -> None:
    """团队等待超时状态属于当前根任务，并且初始值必须为 False。"""

    runtime, _ = create_runtime_context()

    assert runtime.team_wait_timed_out is False

    runtime.team_wait_timed_out = True

    assert runtime.team_wait_timed_out is True


def test_runtime_context_slots_reject_unknown_state() -> None:
    """未知字段应立即失败，避免拼写错误静默污染运行时状态。"""

    runtime, _ = create_runtime_context()

    with pytest.raises(AttributeError):
        runtime.unknown_runtime_state = True  # type: ignore[attr-defined]
