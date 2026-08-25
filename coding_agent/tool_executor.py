"""连接权限、人工审批、Hooks 与真实工具实现的执行器。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from coding_agent.background import BackgroundManager
from coding_agent.command_tools import (
    DEFAULT_COMMAND_TIMEOUT_SECONDS,
    run_command,
    validate_command_request,
)
from coding_agent.cron.tools import (
    CronToolAdapter,
)
from coding_agent.errors import SubagentExecutionError
from coding_agent.hooks import (
    HookEvent,
    HookRegistry,
    ToolCallContext,
    ToolCallOutcome,
    create_default_hook_registry,
)
from coding_agent.mcp_runtime import (
    MCPRuntimeError,
    MCPToolPool,
    MCPToolRegistry,
)
from coding_agent.permissions import (
    ApprovalCallback,
    PermissionHook,
)
from coding_agent.planning import PlanStore
from coding_agent.skills import SkillLoader
from coding_agent.tasks.errors import TaskSystemError
from coding_agent.tasks.service import TaskService
from coding_agent.teams.errors import TeamError
from coding_agent.workflows.errors import WorkflowError
from coding_agent.workspace_tools import (
    MAX_READ_LINES,
    edit_file,
    glob_files,
    list_files,
    read_file,
    search_text,
    workspace_root_scope,
    write_file,
)

if TYPE_CHECKING:
    from coding_agent.teams.coordinator import TeamCoordinator
    from coding_agent.workflows.service import WorkflowService

# Explorer 调查任务 → Explorer 最终调查报告。
SubagentCallback = Callable[[str], str]


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """执行工具时需要由上层注入的运行时依赖。"""

    # update_plan 需要访问当前根任务的计划状态。
    plan_store: PlanStore | None = None

    # delegate_to_explorer 需要调用上层创建好的 Explorer。
    subagent_callback: SubagentCallback | None = None

    # load_skill 使用的当前 Skill 目录。
    skill_loader: SkillLoader | None = None

    # S10 持久化任务服务；与会话级 PlanStore 相互独立。
    task_service: TaskService | None = None

    # S11 后台命令执行管理器。
    #
    # Manager 必须由当前根 Agent 创建并注入，
    # 不能在每个工具调用中重新创建，否则后台 Job
    # 和完成通知会在工具调用结束后丢失。
    background_manager: BackgroundManager | None = None

    # S12 Cron 工具适配器。
    #
    # Adapter 必须由根 Agent Harness 创建并注入，
    # 不能在每次工具调用中重新创建。
    #
    # 如果每次调用都创建新的 Scheduler，
    # durable=false 的会话计划和内存投递队列会丢失。
    cron_tool_adapter: CronToolAdapter | None = None

    # 当前真实工具调用 ID。
    #
    # 该 ID 由 Harness 从模型响应中取得，
    # 只用于审计 Background Job 的来源，
    # 不能信任模型自己在参数中提供 ID。
    tool_call_id: str = "internal_tool_call"

    # owner 必须由 Harness 注入，不能信任模型参数。
    agent_name: str = "main-agent"

    # S13 Teammate 可以绑定到任务独占的 Git Worktree。
    # 该目录由 Harness 解析和校验，模型不能自行传入。
    workspace_root: Path | None = None

    # S13 Lead 侧团队门面。模型只能通过注册工具访问，不能直接取得 Runtime。
    team_coordinator: TeamCoordinator | None = None

    # S14 MCP 外部工具注册表；连接和工具发现由 Harness 管理。
    mcp_registry: MCPToolRegistry | None = None

    # S16 可信 Workflow Runtime 门面。
    workflow_service: WorkflowService | None = None


# 所有 Handler 使用统一签名：
# 第一个参数是模型传入的工具参数；
# 第二个参数是运行时依赖；
# 返回值是“工具结果文本 + 是否为错误”。
ToolHandler = Callable[
    [dict[str, Any], ToolExecutionContext],
    tuple[str, bool],
]


def create_tool_hook_registry(
    approval_callback: ApprovalCallback | None,
    mcp_registry: MCPToolRegistry | None = None,
) -> HookRegistry:
    """为一次工具执行创建默认 Hook Registry。"""

    # 先创建审计 Hooks。
    registry = create_default_hook_registry()

    # PermissionHook 持有当前运行入口提供的审批回调。
    permission_hook = PermissionHook(
        approval_callback=approval_callback,
        external_permission_resolver=(
            mcp_registry.permission_for if mcp_registry is not None else None
        ),
    )

    # 审计 Hook 已先注册，因此会先记录 tool_started，
    # 随后 PermissionHook 决定是否允许进入 Handler。
    registry.register(
        HookEvent.PRE_TOOL_USE,
        permission_hook.before_tool,
    )

    return registry


def ensure_permission_hook(
    registry: HookRegistry,
    *,
    approval_callback: ApprovalCallback | None,
    mcp_registry: MCPToolRegistry | None = None,
) -> HookRegistry:
    """保证扩展 Hook Registry 不能移除宿主权限边界。

    调用方可以注入审计、追踪或业务 Hook，但 PermissionHook 属于
    Harness 的系统安全链。已经安装时保持原顺序；缺失时追加一个
    与当前 MCP Registry 绑定的权限 Hook。
    """

    permission_installed = any(
        isinstance(getattr(handler, "__self__", None), PermissionHook)
        for handler in registry.handlers_for(HookEvent.PRE_TOOL_USE)
    )
    if permission_installed:
        return registry

    permission_hook = PermissionHook(
        approval_callback=approval_callback,
        external_permission_resolver=(
            mcp_registry.permission_for if mcp_registry is not None else None
        ),
    )
    registry.register(HookEvent.PRE_TOOL_USE, permission_hook.before_tool)
    return registry


def request_user_approval(
    tool_name: str,
    tool_input: dict[str, Any],
    reason: str,
) -> bool:
    """在执行有副作用的工具前请求用户确认。"""

    print("\n===== 需要人工审批 =====")
    print(f"工具：{tool_name}")
    print(f"原因：{reason}")

    # 审批界面只显示写入内容的预览，
    # 避免模型提交的大段文本淹没控制台。
    display_input = dict(tool_input)

    for text_field in (
        "content",
        "old_text",
        "new_text",
    ):
        field_value = display_input.get(text_field)

        if isinstance(field_value, str) and len(field_value) > 500:
            display_input[text_field] = (
                field_value[:500] + f"...[内容已截断，原始长度 {len(field_value)} 字符]"
            )

    raw_arguments = display_input.get("arguments")

    if isinstance(raw_arguments, list):
        visible_arguments: list[str] = []

        for argument in raw_arguments[:20]:
            argument_text = str(argument)

            if len(argument_text) > 200:
                argument_text = argument_text[:200] + "...[参数已截断]"

            visible_arguments.append(argument_text)

        if len(raw_arguments) > 20:
            visible_arguments.append(f"...[剩余 {len(raw_arguments) - 20} 个参数未显示]")

        display_input["arguments"] = visible_arguments

    print("参数：" + json.dumps(display_input, ensure_ascii=False, indent=2))

    answer = input("是否允许执行？输入 y 批准，其他输入拒绝：").strip().lower()
    return answer in {"y", "yes", "是", "允许"}


def _handle_list_files(
    tool_input: dict[str, Any],
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行目录列表工具。"""

    result = list_files(path=tool_input.get("path", "."))
    return result, False


def _handle_glob_files(
    tool_input: dict[str, Any],
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行文件路径模式匹配工具。"""

    result = glob_files(
        pattern=tool_input["pattern"],
        path=tool_input.get("path", "."),
    )

    return result, False


def _handle_read_file(
    tool_input: dict[str, Any],
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行文件读取工具。"""

    result = read_file(
        path=tool_input["path"],
        start_line=tool_input.get("start_line", 1),
        max_lines=tool_input.get("max_lines", MAX_READ_LINES),
    )
    return result, False


def _handle_search_text(
    tool_input: dict[str, Any],
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行文本搜索工具。"""

    result = search_text(
        query=tool_input["query"],
        path=tool_input.get("path", "."),
    )
    return result, False


def _handle_write_file(
    tool_input: dict[str, Any],
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行文件写入工具。"""

    result = write_file(
        path=tool_input["path"],
        content=tool_input["content"],
    )
    return result, False


def _handle_edit_file(
    tool_input: dict[str, Any],
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行已有文件的唯一文本精确替换。"""

    result = edit_file(
        path=tool_input["path"],
        old_text=tool_input["old_text"],
        new_text=tool_input["new_text"],
    )

    return result, False


def _handle_run_command(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """
    同步执行或提交后台受限命令。

    run_in_background 缺省为 False，
    保持原有同步工具行为兼容。
    """

    program = tool_input["program"]
    arguments = tool_input.get(
        "arguments",
        [],
    )
    timeout_seconds = tool_input.get(
        "timeout_seconds",
        DEFAULT_COMMAND_TIMEOUT_SECONDS,
    )
    run_in_background = tool_input.get(
        "run_in_background",
        False,
    )

    # Schema 会约束模型请求，但内部测试或其他 Python
    # 调用方可能绕过 Schema，因此 Handler 仍要防御。
    if not isinstance(run_in_background, bool):
        return (
            "run_in_background 必须是布尔值",
            True,
        )

    if not run_in_background:
        # 未显式开启后台模式时，
        # 完全保留原同步命令执行语义。
        execution_result = run_command(
            program=program,
            arguments=arguments,
            timeout_seconds=timeout_seconds,
        )

        return (
            execution_result.format_for_agent(),
            execution_result.is_error,
        )

    if context.background_manager is None:
        return (
            "BackgroundManager 尚未初始化",
            True,
        )

    # 必须先预检，再返回“后台 Job 已接受”。
    #
    # 真正执行时 LocalCommandRunner 还会再次检查，
    # 用于防御预检与执行之间的文件状态变化。
    (
        normalized_program,
        normalized_arguments,
    ) = validate_command_request(
        program=program,
        arguments=arguments,
        timeout_seconds=timeout_seconds,
    )

    job = context.background_manager.submit(
        source_tool_call_id=context.tool_call_id,
        agent_name=context.agent_name,
        program=normalized_program,
        arguments=normalized_arguments,
        timeout_seconds=timeout_seconds,
    )

    # Thread.start() 本身极少失败。
    # 如果发生，Manager 会立即返回 FAILED Job。
    if job.is_terminal:
        return (
            (
                "后台命令启动失败：\n"
                f"Background Job ID：{job.job_id}\n"
                f"状态：{job.status.value}\n"
                f"错误：{job.error or '未知错误'}"
            ),
            True,
        )

    command_display = json.dumps(
        [
            job.program,
            *job.arguments,
        ],
        ensure_ascii=False,
    )

    return (
        (
            "后台命令已接受：\n"
            f"Background Job ID：{job.job_id}\n"
            f"命令：{command_display}\n"
            f"超时：{job.timeout_seconds} 秒\n"
            "状态：running\n"
            "完成结果将在后续轮次作为独立通知提供；"
            "不要重复执行相同命令。"
        ),
        False,
    )


def _require_cron_tool_adapter(
    context: ToolExecutionContext,
) -> CronToolAdapter | None:
    """
    取得当前根任务共享的 Cron Adapter。

    这里返回 None，由 Handler 转换成模型可理解的工具错误，
    不把 Harness 尚未注入依赖伪装成用户参数错误。
    """

    return context.cron_tool_adapter


def _handle_schedule_cron(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """创建未来任务计划。"""

    adapter = _require_cron_tool_adapter(context)

    if adapter is None:
        return (
            "CronToolAdapter 尚未初始化",
            True,
        )

    result = adapter.schedule(tool_input)

    return result, False


def _handle_list_crons(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """列出当前可见的 Cron 计划。"""

    adapter = _require_cron_tool_adapter(context)

    if adapter is None:
        return (
            "CronToolAdapter 尚未初始化",
            True,
        )

    result = adapter.list_jobs(tool_input)

    return result, False


def _handle_cancel_cron(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """取消指定 Cron 计划。"""

    adapter = _require_cron_tool_adapter(context)

    if adapter is None:
        return (
            "CronToolAdapter 尚未初始化",
            True,
        )

    result = adapter.cancel(tool_input)

    return result, False


def _handle_update_plan(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """创建或更新当前根任务的结构化计划。"""

    if context.plan_store is None:
        return "计划工具尚未初始化", True

    result = context.plan_store.update(raw_items=tool_input["items"])
    return result, False


def _require_task_service(context: ToolExecutionContext) -> TaskService:
    """取得任务服务，未初始化时返回明确错误。"""

    if context.task_service is None:
        raise TaskSystemError("TaskService 尚未初始化")
    return context.task_service


def _handle_create_task(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """创建持久化任务并返回真实 ID。"""

    service = _require_task_service(context)
    task = service.create(
        subject=tool_input["subject"],
        description=tool_input.get("description", ""),
    )
    return f"已创建 {task.task_id}: {task.subject}", False


def _handle_update_task(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """为已有任务追加依赖边。"""

    service = _require_task_service(context)
    task = service.add_dependencies(
        task_id=tool_input["task_id"],
        dependency_ids=tool_input["addBlockedBy"],
    )
    dependencies = ", ".join(task.blocked_by) or "无"
    return f"已更新 {task.task_id} blockedBy: {dependencies}", False


def _handle_list_tasks(
    _tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """列出任务板和当前就绪任务。"""

    return _require_task_service(context).render_list(), False


def _handle_get_task(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """读取单条完整任务记录。"""

    service = _require_task_service(context)
    return service.render_task(service.get(tool_input["task_id"])), False


def _handle_claim_task(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """以当前真实 Agent 身份认领任务。"""

    service = _require_task_service(context)
    task = service.claim(
        task_id=tool_input["task_id"],
        owner=context.agent_name,
    )
    return f"已认领 {task.task_id}: {task.subject} owner={task.owner}", False


def _handle_complete_task(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """完成当前 Agent 拥有的任务并报告新解锁节点。"""

    service = _require_task_service(context)
    task, newly_ready = service.complete(
        task_id=tool_input["task_id"],
        owner=context.agent_name,
    )
    result = f"已完成 {task.task_id}: {task.subject}"
    if newly_ready:
        result += "\n刚刚解锁：" + ", ".join(
            f"{item.task_id}({item.subject})" for item in newly_ready
        )
    return result, False


def _handle_load_skill(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """按名称加载当前注册 Skill 的完整说明。"""

    if context.skill_loader is None:
        return "SkillLoader 尚未初始化", True

    skill_name = tool_input["name"]

    content = context.skill_loader.load(
        skill_name,
    )

    # 使用明确边界标记，帮助模型区分
    # Skill 内容与普通工具输出。
    result = f'<loaded-skill name="{skill_name}">\n{content}\n</loaded-skill>'

    return result, False


def _handle_delegate_to_explorer(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """把只读调查任务委派给 Explorer 子 Agent。"""

    if context.subagent_callback is None:
        return "Explorer 子 Agent 尚未注册", True

    task = tool_input["task"]

    # 工具执行器不知道 Explorer 的内部实现，
    # 这里只调用上层注入的统一委派回调。
    report = context.subagent_callback(task)

    if not report.strip():
        return "Explorer 子 Agent 没有返回调查报告", True

    return report, False


def _require_team_coordinator(
    context: ToolExecutionContext,
) -> TeamCoordinator | None:
    """取得当前根任务的 TeamCoordinator。"""

    return context.team_coordinator


def _require_lead_identity(context: ToolExecutionContext) -> tuple[str, bool] | None:
    """Lead-only 工具不能只依靠“未暴露 Schema”这一层保护。"""

    if context.agent_name not in {"main-agent", "lead"}:
        return "该工具仅允许 Lead 调用", True
    return None


def _handle_spawn_teammate(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    if denied := _require_lead_identity(context):
        return denied
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    record = coordinator.spawn_teammate(
        name=tool_input["name"],
        role=tool_input["role"],
        prompt=tool_input["prompt"],
        task_id=tool_input.get("task_id"),
        require_plan=tool_input.get("require_plan", False),
    )
    return "Teammate 已启动：\n" + json.dumps(record.to_dict(), ensure_ascii=False, indent=2), False


def _handle_list_teammates(
    _tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    if denied := _require_lead_identity(context):
        return denied
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    return coordinator.list_teammates(), False


def _handle_send_message(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    sender = "lead" if context.agent_name == "main-agent" else context.agent_name
    message = coordinator.send_message(
        sender=sender,
        recipient=tool_input["recipient"],
        content=tool_input["content"],
    )
    return f"团队消息已发送：{message.message_id}", False


def _handle_request_teammate_plan(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    if denied := _require_lead_identity(context):
        return denied
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    request = coordinator.protocol_manager.request_plan(
        tool_input["name"], instruction=tool_input["instruction"]
    )
    return f"计划请求已发送：request_id={request.request_id}", False


def _handle_review_teammate_plan(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    if denied := _require_lead_identity(context):
        return denied
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    request = coordinator.protocol_manager.review_plan(
        tool_input["request_id"],
        approve=tool_input["approve"],
        feedback=tool_input["feedback"],
    )
    return f"计划审批完成：status={request.status.value}", False


def _handle_request_teammate_shutdown(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    if denied := _require_lead_identity(context):
        return denied
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    request = coordinator.protocol_manager.request_shutdown(
        tool_input["name"], reason=tool_input["reason"]
    )
    return f"平滑停止请求已发送：request_id={request.request_id}", False


def _handle_create_worktree(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    if denied := _require_lead_identity(context):
        return denied
    coordinator = _require_team_coordinator(context)
    if coordinator is None:
        return "TeamCoordinator 尚未初始化", True
    return coordinator.create_worktree(
        name=tool_input["name"], task_id=tool_input["task_id"]
    ), False


def _handle_connect_mcp(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """连接 MCP Server；工具池将在下一轮模型请求前重新组装。"""

    if context.mcp_registry is None:
        return "MCPToolRegistry 尚未初始化", True
    return context.mcp_registry.connect(tool_input["name"]), False


def _handle_workflow(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """运行宿主注册的固定编排；模型不能传入脚本。"""

    if context.workflow_service is None:
        return "WorkflowService 尚未初始化", True
    return context.workflow_service.call(tool_input)


TOOL_HANDLERS: dict[str, ToolHandler] = {
    "list_files": _handle_list_files,
    "glob_files": _handle_glob_files,
    "read_file": _handle_read_file,
    "search_text": _handle_search_text,
    "write_file": _handle_write_file,
    "edit_file": _handle_edit_file,
    "load_skill": _handle_load_skill,
    "run_command": _handle_run_command,
    "update_plan": _handle_update_plan,
    "create_task": _handle_create_task,
    "update_task": _handle_update_task,
    "list_tasks": _handle_list_tasks,
    "get_task": _handle_get_task,
    "claim_task": _handle_claim_task,
    "complete_task": _handle_complete_task,
    "delegate_to_explorer": _handle_delegate_to_explorer,
    "schedule_cron": _handle_schedule_cron,
    "list_crons": _handle_list_crons,
    "cancel_cron": _handle_cancel_cron,
    "spawn_teammate": _handle_spawn_teammate,
    "list_teammates": _handle_list_teammates,
    "send_message": _handle_send_message,
    "request_teammate_plan": _handle_request_teammate_plan,
    "review_teammate_plan": _handle_review_teammate_plan,
    "request_teammate_shutdown": _handle_request_teammate_shutdown,
    "create_worktree": _handle_create_worktree,
    "connect_mcp": _handle_connect_mcp,
    "Workflow": _handle_workflow,
}


def _dispatch_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    plan_store: PlanStore | None = None,
    skill_loader: SkillLoader | None = None,
    subagent_callback: SubagentCallback | None = None,
    task_service: TaskService | None = None,
    background_manager: BackgroundManager | None = None,
    cron_tool_adapter: CronToolAdapter | None = None,
    tool_call_id: str = "internal_tool_call",
    agent_name: str = "main-agent",
    workspace_root: Path | None = None,
    team_coordinator: TeamCoordinator | None = None,
    mcp_registry: MCPToolRegistry | None = None,
    mcp_tool_pool: MCPToolPool | None = None,
    workflow_service: WorkflowService | None = None,
) -> tuple[str, bool]:
    """调用已经通过 Hook 检查的真实工具 Handler。"""

    try:
        handler = TOOL_HANDLERS.get(tool_name)

        # 主 Agent 会注入模型本轮实际看到的 MCPToolPool 快照。
        # 兼容旧测试调用方时，才从 Registry 临时生成一次快照。
        active_mcp_tool_pool = mcp_tool_pool
        if active_mcp_tool_pool is None and mcp_registry is not None:
            active_mcp_tool_pool = mcp_registry.assemble_tool_pool()

        if (
            handler is None
            and active_mcp_tool_pool is not None
            and active_mcp_tool_pool.contains(tool_name)
        ):
            # Schema 与 Handler 都来自同一轮快照，避免执行阶段能力漂移。
            def call_mcp_tool(
                current_input: dict[str, Any],
                _context: ToolExecutionContext,
            ) -> tuple[str, bool]:
                call_result = active_mcp_tool_pool.call_tool(
                    tool_name,
                    current_input,
                )
                return call_result.content, call_result.is_error

            handler = call_mcp_tool
    except MCPRuntimeError as error:
        return str(error), True

    if handler is None:
        return f"未知工具：{tool_name}", True

    runtime_context = ToolExecutionContext(
        plan_store=plan_store,
        subagent_callback=subagent_callback,
        skill_loader=skill_loader,
        task_service=task_service,
        background_manager=background_manager,
        cron_tool_adapter=cron_tool_adapter,
        tool_call_id=tool_call_id,
        agent_name=agent_name,
        workspace_root=workspace_root,
        team_coordinator=team_coordinator,
        mcp_registry=mcp_registry,
        workflow_service=workflow_service,
    )

    try:
        if workspace_root is None:
            return handler(tool_input, runtime_context)

        with workspace_root_scope(workspace_root):
            return handler(tool_input, runtime_context)

    except SubagentExecutionError as error:
        return (
            f"Explorer 子 Agent 执行失败：{error}",
            True,
        )
    except TaskSystemError as error:
        return str(error), True
    except TeamError as error:
        return str(error), True
    except MCPRuntimeError as error:
        return str(error), True
    except WorkflowError as error:
        return str(error), True
    except KeyError as error:
        return f"工具缺少必填参数：{error.args[0]}", True
    except (TypeError, ValueError, OSError) as error:
        return str(error), True


def execute_tool_with_hooks(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    agent_round: int,
    approval_callback: ApprovalCallback | None = None,
    plan_store: PlanStore | None = None,
    subagent_callback: SubagentCallback | None = None,
    agent_name: str = "main-agent",
    hook_registry: HookRegistry | None = None,
    skill_loader: SkillLoader | None = None,
    task_service: TaskService | None = None,
    background_manager: BackgroundManager | None = None,
    cron_tool_adapter: CronToolAdapter | None = None,
    workspace_root: Path | None = None,
    team_coordinator: TeamCoordinator | None = None,
    mcp_registry: MCPToolRegistry | None = None,
    mcp_tool_pool: MCPToolPool | None = None,
    workflow_service: WorkflowService | None = None,
) -> tuple[str, bool]:
    """执行工具，并在工具生命周期前后触发 Hooks。"""

    active_hook_registry = (
        hook_registry
        if hook_registry is not None
        else create_tool_hook_registry(
            approval_callback=approval_callback,
            mcp_registry=mcp_registry,
        )
    )

    context = ToolCallContext(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        tool_input=tool_input,
        agent_round=agent_round,
        agent_name=agent_name,
    )

    started_at = perf_counter()

    try:
        pre_tool_result = active_hook_registry.trigger(
            HookEvent.PRE_TOOL_USE,
            context,
        )

        if pre_tool_result.blocked:
            blocked_result = pre_tool_result.reason or "工具调用被 PreToolUse Hook 拒绝"

            elapsed_ms = int((perf_counter() - started_at) * 1000)

            # 即使工具在 PreToolUse 阶段被拒绝，
            # 也生成一次错误结果供审计 Hook 记录。
            blocked_outcome = ToolCallOutcome(
                result=blocked_result,
                is_error=True,
                elapsed_ms=elapsed_ms,
            )

            active_hook_registry.trigger(
                HookEvent.POST_TOOL_USE,
                context,
                blocked_outcome,
            )

            return blocked_result, True

        result, is_error = _dispatch_tool(
            tool_name=tool_name,
            tool_input=tool_input,
            plan_store=plan_store,
            subagent_callback=subagent_callback,
            skill_loader=skill_loader,
            task_service=task_service,
            background_manager=background_manager,
            tool_call_id=tool_call_id,
            agent_name=agent_name,
            cron_tool_adapter=(cron_tool_adapter),
            workspace_root=workspace_root,
            team_coordinator=team_coordinator,
            mcp_registry=mcp_registry,
            mcp_tool_pool=mcp_tool_pool,
            workflow_service=workflow_service,
        )

    except Exception as error:
        elapsed_ms = int((perf_counter() - started_at) * 1000)

        active_hook_registry.trigger(
            HookEvent.TOOL_ERROR,
            context,
            error,
            elapsed_ms,
        )

        raise

    elapsed_ms = int((perf_counter() - started_at) * 1000)
    outcome = ToolCallOutcome(
        result=result,
        is_error=is_error,
        elapsed_ms=elapsed_ms,
    )

    active_hook_registry.trigger(
        HookEvent.POST_TOOL_USE,
        context,
        outcome,
    )

    return result, is_error
