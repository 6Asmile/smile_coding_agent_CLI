"""S15 Integrated Harness 的根任务运行时上下文。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from coding_agent.background import BackgroundManager
from coding_agent.cron.tools import CronToolAdapter
from coding_agent.delegation import ExplorerDelegator
from coding_agent.hooks import HookRegistry
from coding_agent.mcp_runtime import MCPToolRegistry
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.planning import (
    PlanReminderTracker,
    PlanStore,
)
from coding_agent.skills import SkillLoader
from coding_agent.tasks.service import TaskService
from coding_agent.teams.coordinator import TeamCoordinator

if TYPE_CHECKING:
    from coding_agent.workflows.service import WorkflowService


@dataclass(slots=True)
class AgentRuntimeContext:
    """
    保存一次根 Agent 任务执行期间所依赖的运行时对象。

    这个类只负责保存依赖和可变状态，不负责创建对象。
    对象创建将在后续的 Runtime Factory 中统一完成。

    生命周期说明：
    - cron_tool_adapter 和 team_coordinator 通常由 CLI 应用层创建，
      当前根任务只是借用它们；
    - 其余可变组件通常由当前根任务独占；
    - 单轮 MCP 工具池不保存在这里，因为连接 MCP Server 后，
      每轮都必须重新生成最新工具快照。
    """

    # 当前根任务使用的工具执行 Hook。
    hook_registry: HookRegistry

    # 应用级 Cron Adapter，可能跨多个用户任务复用。
    cron_tool_adapter: CronToolAdapter

    # 应用级 Team Coordinator。
    # 未启用 Agent Team 时允许为 None。
    team_coordinator: TeamCoordinator | None

    # 当前根任务独占的 MCP Server 连接注册表。
    mcp_registry: MCPToolRegistry

    # 当前根任务启动时扫描得到的 Skill Loader。
    skill_loader: SkillLoader

    # 跨会话 Memory 的持久化存储。
    # Store 可以引用持久数据，但 Recall 结果仍属于当前根任务。
    memory_store: FileMemoryStore

    # 当前根任务独占的结构化计划状态。
    plan_store: PlanStore

    # 当前根任务使用的持久化任务服务。
    task_service: TaskService

    # 当前根任务独占的后台任务管理器和通知队列。
    background_manager: BackgroundManager

    # 当前根任务独占的计划提醒状态。
    plan_reminder_tracker: PlanReminderTracker

    # 当前根任务独占的 Explorer 委派预算和运行状态。
    explorer_delegator: ExplorerDelegator

    # Agent 的短期对话上下文。
    messages: list[dict[str, Any]]

    # S16 Workflow Runtime 在模型客户端创建后由 Harness 注入。
    workflow_service: WorkflowService | None = None

    # 同一次根任务最多等待一次 Team 终态事件。
    team_wait_timed_out: bool = False
