"""Coding Agent 工具权限策略。"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any
import json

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
    "search_text",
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
# 只修改当前 Agent 内部状态，不修改用户文件或外部系统。
SAFE_INTERNAL_TOOLS = {
    "update_plan",
    "delegate_to_explorer",
}

def evaluate_tool_call(
    tool_name: str,
    tool_input: dict[str, Any],
) -> PermissionResult:
    """
    根据工具名称和参数判断是否允许执行。

    当前只做工具级权限判断。
    路径、文件类型和内容大小仍由工具实现负责校验。
    """

    if (tool_name in READ_ONLY_TOOLS
        or tool_name in SAFE_INTERNAL_TOOLS):
        return PermissionResult(
            decision=PermissionDecision.ALLOW,
            reason="该工具没有高风险外部副作用",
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
            arguments = [
                str(argument)
                for argument in raw_arguments
            ]
        else:
            arguments = [
                "<arguments 不是列表>"
            ]

        command_preview = json.dumps(
            [program, *arguments],
            ensure_ascii=False,
        )

        return PermissionResult(
            decision=PermissionDecision.ASK,
            reason=(
                "该操作将启动受限子进程："
                f"{command_preview}"
            ),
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