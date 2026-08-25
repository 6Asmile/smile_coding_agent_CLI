"""Coding Agent 工具权限策略。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from coding_agent.hooks import (
    HookResult,
    ToolCallContext,
)
from coding_agent.tool_validation import validate_builtin_tool_input

# 工具名、工具参数、审批原因 → 用户是否批准。
ApprovalCallback = Callable[
    [
        str,
        dict[str, Any],
        str,
    ],
    bool,
]


class PermissionDecision(StrEnum):
    """工具调用的三种权限判定。"""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PermissionResult:
    """一次工具调用的权限判定结果。"""

    decision: PermissionDecision
    reason: str


# 只读工具不会修改工作区，可以自动执行。
READ_ONLY_TOOLS = {
    "glob_files",
    "list_files",
    "read_file",
    "load_skill",
    "search_text",
    "get_task",
    "list_tasks",
    "list_crons",
    "list_teammates",
}

# 写操作具有副作用，当前阶段必须由用户批准。
WRITE_TOOLS = {
    "edit_file",
    "write_file",
}
# 命令工具会启动子进程、执行项目代码并消耗系统资源。
# 即使命令看似只读，第一阶段也必须由用户批准。
COMMAND_TOOLS = {
    "run_command",
}
# Cron 修改工具会改变未来的系统行为。
#
# schedule_cron 会建立未来自动执行；
# cancel_cron 会删除已有计划。
#
# 即使它们不直接修改工作区文件，
# 也必须由用户明确批准。
CRON_MUTATION_TOOLS = {
    "schedule_cron",
    "cancel_cron",
}

# 创建成员或 Worktree 会启动线程、创建分支和目录，必须由当前用户在
# Lead 工具边界明确批准。一次批准后，Teammate 只能在受限工作区内运行。
TEAM_LIFECYCLE_TOOLS = {
    "spawn_teammate",
    "create_worktree",
    "request_teammate_shutdown",
}
# 只修改当前 Agent 内部状态，不修改用户文件或外部系统。
SAFE_INTERNAL_TOOLS = {
    "claim_task",
    "complete_task",
    "create_task",
    "update_plan",
    "update_task",
    "delegate_to_explorer",
    "send_message",
    "request_teammate_plan",
    "review_teammate_plan",
    "submit_plan",
    # 连接 Server 只改变本次 Harness 的可用工具池，
    # 不直接修改工作区或外部业务数据。
    "connect_mcp",
    # Workflow 只能运行宿主注册的无外部副作用编排；模型不能上传代码。
    "Workflow",
}

ExternalPermissionResolver = Callable[[str], str]


def evaluate_tool_call(
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    external_permission: str | None = None,
) -> PermissionResult:
    """
    根据工具名称和参数判断是否允许执行。

    当前只做工具级权限判断。
    路径、文件类型和内容大小仍由工具实现负责校验。
    """

    if tool_name in READ_ONLY_TOOLS or tool_name in SAFE_INTERNAL_TOOLS:
        return PermissionResult(
            decision=PermissionDecision.ALLOW,
            reason="该工具没有高风险外部副作用",
        )

    # MCP Server 的 readOnlyHint/destructiveHint 只是服务端声明，
    # 最终授权必须来自 Host 自己维护的策略。
    if tool_name.startswith("mcp__"):
        if external_permission is None:
            return PermissionResult(
                decision=PermissionDecision.DENY,
                reason="MCP 工具没有 Host 权限策略",
            )
        try:
            decision = PermissionDecision(external_permission)
        except ValueError:
            return PermissionResult(
                decision=PermissionDecision.DENY,
                reason=f"MCP 工具权限策略非法：{external_permission!r}",
            )
        return PermissionResult(
            decision=decision,
            reason=f"MCP 外部工具使用 Host 策略：{external_permission}",
        )

    if tool_name in COMMAND_TOOLS:
        program = str(
            tool_input.get(
                "program",
                "<未提供程序>",
            )
        )

        raw_arguments = tool_input.get(
            "arguments",
            [],
        )

        if isinstance(raw_arguments, list):
            arguments = [str(argument) for argument in raw_arguments]
        else:
            arguments = ["<arguments 不是列表>"]

        command_preview = json.dumps(
            [program, *arguments],
            ensure_ascii=False,
        )

        return PermissionResult(
            decision=PermissionDecision.ASK,
            reason=(f"该操作将启动受限子进程：{command_preview}"),
        )

    if tool_name in TEAM_LIFECYCLE_TOOLS:
        return PermissionResult(
            decision=PermissionDecision.ASK,
            reason=f"该操作会改变 Agent Team 运行状态：{tool_name}",
        )

    if tool_name in CRON_MUTATION_TOOLS:
        if tool_name == "schedule_cron":
            cron_expression = str(
                tool_input.get(
                    "cron",
                    "<未提供 Cron 表达式>",
                )
            )
            prompt = str(
                tool_input.get(
                    "prompt",
                    "<未提供任务描述>",
                )
            )
            durable = tool_input.get(
                "durable",
                True,
            )

            return PermissionResult(
                decision=PermissionDecision.ASK,
                reason=(
                    "该操作将创建未来自动执行的 "
                    "Cron 任务："
                    f"cron={cron_expression!r}，"
                    f"prompt={prompt!r}，"
                    f"durable={durable!r}"
                ),
            )

        job_id = str(
            tool_input.get(
                "job_id",
                "<未提供 Job ID>",
            )
        )

        return PermissionResult(
            decision=PermissionDecision.ASK,
            reason=(f"该操作将取消 Cron 任务：{job_id}"),
        )

    if tool_name in WRITE_TOOLS:
        path = str(tool_input.get("path", "<未提供路径>"))

        return PermissionResult(
            decision=PermissionDecision.ASK,
            reason=f"该操作将修改工作区文件：{path}",
        )

    # 默认拒绝，而不是默认允许。
    # 新增工具后如果忘记配置权限，它也不会被意外执行。
    return PermissionResult(
        decision=PermissionDecision.DENY,
        reason=f"工具未注册权限规则：{tool_name}",
    )


class PermissionHook:
    """在 PreToolUse 阶段执行工具权限策略。"""

    def __init__(
        self,
        approval_callback: ApprovalCallback | None,
        external_permission_resolver: ExternalPermissionResolver | None = None,
    ) -> None:
        # 审批回调属于一次 Agent 运行时依赖，
        # 不应该由权限策略模块直接读取控制台。
        self._approval_callback = approval_callback
        self._external_permission_resolver = external_permission_resolver

    def before_tool(
        self,
        context: ToolCallContext,
    ) -> HookResult | None:
        """检查权限，必要时请求审批或阻止工具执行。"""

        # 必须先验证参数，再决定是否需要用户批准。
        #
        # 否则 write_file {} 这样的畸形调用会先弹出审批；用户即使批准，
        # 后续 Handler 仍只能因缺少 path/content 而失败，既浪费一次审批，
        # 也会诱导模型进入重复调用循环。
        validation_error = validate_builtin_tool_input(
            context.tool_name,
            context.tool_input,
        )
        if validation_error is not None:
            return HookResult(
                blocked=True,
                reason=validation_error,
            )

        permission = evaluate_tool_call(
            tool_name=context.tool_name,
            tool_input=context.tool_input,
            external_permission=(
                self._external_permission_resolver(context.tool_name)
                if (
                    self._external_permission_resolver is not None
                    and context.tool_name.startswith("mcp__")
                )
                else None
            ),
        )

        if permission.decision == PermissionDecision.ALLOW:
            # 返回 None 表示不阻止后续 Hook 和真实 Handler。
            return None

        if permission.decision == PermissionDecision.DENY:
            return HookResult(
                blocked=True,
                reason=(f"工具调用被权限策略拒绝：{permission.reason}"),
            )

        # 运行到这里时，权限判定只能是 ASK。
        if self._approval_callback is None:
            return HookResult(
                blocked=True,
                reason=(f"工具调用需要人工审批：{permission.reason}"),
            )

        approved = self._approval_callback(
            context.tool_name,
            context.tool_input,
            permission.reason,
        )

        if not approved:
            return HookResult(
                blocked=True,
                reason=(f"用户拒绝执行工具：{context.tool_name}"),
            )

        # 用户批准后继续执行真实 Handler。
        return None
