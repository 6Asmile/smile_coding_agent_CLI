"""连接权限、人工审批、Hooks 与真实工具实现的执行器。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from coding_agent.command_tools import DEFAULT_COMMAND_TIMEOUT_SECONDS, run_command
from coding_agent.errors import SubagentExecutionError
from coding_agent.hooks import (
    HookEvent,
    HookRegistry,
    ToolCallContext,
    ToolCallOutcome,
    create_default_hook_registry,
)
from coding_agent.permissions import (
    ApprovalCallback,
    PermissionHook,
)
from coding_agent.planning import PlanStore
from coding_agent.skills import SkillLoader
from coding_agent.workspace_tools import (
    MAX_READ_LINES,
    edit_file,
    glob_files,
    list_files,
    read_file,
    search_text,
    write_file,
)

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
) -> HookRegistry:
    """为一次工具执行创建默认 Hook Registry。"""

    # 先创建审计 Hooks。
    registry = create_default_hook_registry()

    # PermissionHook 持有当前运行入口提供的审批回调。
    permission_hook = PermissionHook(
        approval_callback=approval_callback,
    )

    # 审计 Hook 已先注册，因此会先记录 tool_started，
    # 随后 PermissionHook 决定是否允许进入 Handler。
    registry.register(
        HookEvent.PRE_TOOL_USE,
        permission_hook.before_tool,
    )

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
    _context: ToolExecutionContext,
) -> tuple[str, bool]:
    """执行受限命令，并根据退出状态设置错误标记。"""

    execution_result = run_command(
        program=tool_input["program"],
        arguments=tool_input.get(
            "arguments",
            [],
        ),
        timeout_seconds=tool_input.get(
            "timeout_seconds",
            DEFAULT_COMMAND_TIMEOUT_SECONDS,
        ),
    )

    return (
        execution_result.format_for_agent(),
        execution_result.is_error,
    )


def _handle_update_plan(
    tool_input: dict[str, Any],
    context: ToolExecutionContext,
) -> tuple[str, bool]:
    """创建或更新当前根任务的结构化计划。"""

    if context.plan_store is None:
        return "计划工具尚未初始化", True

    result = context.plan_store.update(raw_items=tool_input["items"])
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
    "delegate_to_explorer": _handle_delegate_to_explorer,
}


def _dispatch_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    plan_store: PlanStore | None = None,
    skill_loader: SkillLoader | None = None,
    subagent_callback: SubagentCallback | None = None,
) -> tuple[str, bool]:
    """调用已经通过 Hook 检查的真实工具 Handler。"""

    handler = TOOL_HANDLERS.get(tool_name)

    if handler is None:
        return f"未知工具：{tool_name}", True

    runtime_context = ToolExecutionContext(
        plan_store=plan_store,
        subagent_callback=subagent_callback,
        skill_loader=skill_loader,
    )

    try:
        return handler(tool_input, runtime_context)

    except SubagentExecutionError as error:
        return (
            f"Explorer 子 Agent 执行失败：{error}",
            True,
        )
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
) -> tuple[str, bool]:
    """执行工具，并在工具生命周期前后触发 Hooks。"""

    active_hook_registry = (
        hook_registry
        if hook_registry is not None
        else create_tool_hook_registry(
            approval_callback=approval_callback,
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
