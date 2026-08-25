"""S15 Integrated Harness 的根任务运行时工厂。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from coding_agent.background import (
    BackgroundManager,
    LocalCommandRunner,
)
from coding_agent.cron.tools import CronToolAdapter
from coding_agent.delegation import ExplorerDelegator
from coding_agent.harness.runtime_context import (
    AgentRuntimeContext,
)
from coding_agent.hooks import HookRegistry
from coding_agent.mcp_runtime import (
    create_default_mcp_registry,
)
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.permissions import ApprovalCallback
from coding_agent.planning import (
    PlanReminderTracker,
    PlanStore,
)
from coding_agent.skills import SkillLoader
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.service import TaskService
from coding_agent.teams.coordinator import TeamCoordinator
from coding_agent.tool_executor import (
    create_tool_hook_registry,
    ensure_permission_hook,
)


def create_agent_runtime_context(
    user_query: str,
    *,
    cron_tool_adapter: CronToolAdapter,
    memory_root: Path,
    task_root: Path,
    approval_callback: ApprovalCallback | None = None,
    hook_registry: HookRegistry | None = None,
    team_coordinator: TeamCoordinator | None = None,
    initial_messages: list[dict[str, Any]] | None = None,
) -> AgentRuntimeContext:
    """
    为一次根 Agent 任务创建完整运行时上下文。

    应用级依赖由外部注入：
    - cron_tool_adapter；
    - team_coordinator；
    - approval_callback。

    根任务级依赖由当前工厂创建：
    - MCP Registry；
    -默认 Hook Registry；
    - Skill Loader；
    - Memory Store；
    - Plan Store；
    - Background Manager；
    - Explorer Delegator；
    -短期消息上下文。
    """

    # MCP Registry 必须先于默认 Hook Registry 创建。
    #
    # PermissionHook 需要使用当前 Registry 查询动态 MCP 工具的
    # Host 权限策略，因此二者必须绑定到同一次根任务。
    mcp_registry = create_default_mcp_registry()

    if hook_registry is None:
        active_hook_registry = create_tool_hook_registry(
            approval_callback=approval_callback,
            mcp_registry=mcp_registry,
        )
    else:
        # 调用方注入的是扩展链，而不是可以替换宿主安全边界的后门。
        active_hook_registry = ensure_permission_hook(
            hook_registry,
            approval_callback=approval_callback,
            mcp_registry=mcp_registry,
        )

    # 每次根任务启动时重新扫描 Skill 目录。
    #
    # Skill 文件可能在不同用户任务之间发生变化，
    # 因此不能把扫描结果永久缓存为模块级全局变量。
    skill_loader = SkillLoader()
    skill_loader.scan()

    # Memory Store 指向跨会话持久化目录。
    #
    # Store 对象属于当前根任务，但它所读取的数据可以跨会话存在。
    memory_store = FileMemoryStore(memory_root)

    # Plan 是当前根任务的临时执行状态，禁止跨任务共享。
    plan_store = PlanStore()

    # Agent Team 使用自己的持久化 TaskService。
    #
    # 如果当前没有 TeamCoordinator，则为普通根任务创建 TaskService。
    task_service = (
        team_coordinator.task_service
        if team_coordinator is not None
        else TaskService(FileTaskStore(task_root))
    )

    # BackgroundManager 必须由当前根任务独占。
    #
    # 否则不同用户任务的后台 Job 和完成通知可能互相污染。
    background_manager = BackgroundManager(
        runner=LocalCommandRunner(),
    )

    # 计划提醒状态属于当前根任务。
    plan_reminder_tracker = PlanReminderTracker()

    # ExplorerDelegator 内部保存当前任务的委派预算，
    # 因此不能跨根任务复用。
    explorer_delegator = ExplorerDelegator()

    # messages 是模型看到的短期对话上下文。
    messages = (
        deepcopy(initial_messages)
        if initial_messages is not None
        else [
            {
                "role": "user",
                "content": user_query,
            }
        ]
    )
    if not messages:
        raise ValueError("initial_messages 不能为空")
    if messages[-1].get("role") != "user" or messages[-1].get("content") != user_query:
        raise ValueError("initial_messages 最后一条必须是当前 user_query")

    return AgentRuntimeContext(
        hook_registry=active_hook_registry,
        cron_tool_adapter=cron_tool_adapter,
        team_coordinator=team_coordinator,
        mcp_registry=mcp_registry,
        skill_loader=skill_loader,
        memory_store=memory_store,
        plan_store=plan_store,
        task_service=task_service,
        background_manager=background_manager,
        plan_reminder_tracker=plan_reminder_tracker,
        explorer_delegator=explorer_delegator,
        messages=messages,
    )
