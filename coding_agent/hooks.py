"""Coding Agent 工具执行 Hooks。"""

import json
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ToolCallContext:
    """一次工具调用的上下文。"""

    tool_call_id: str
    tool_name: str
    tool_input: dict[str, Any]
    agent_round: int
    # 标识工具调用来自主 Agent 还是子 Agent。
    agent_name: str = "main-agent"


@dataclass(frozen=True, slots=True)
class ToolCallOutcome:
    """一次正常结束的工具调用结果。"""

    result: str
    is_error: bool
    elapsed_ms: int


class ToolHook(Protocol):
    """工具执行 Hook 必须实现的接口。"""

    def before_tool(
        self,
        context: ToolCallContext,
    ) -> None:
        """工具进入权限检查和执行流程之前触发。"""

    def after_tool(
        self,
        context: ToolCallContext,
        outcome: ToolCallOutcome,
    ) -> None:
        """工具正常返回结果之后触发。"""

    def on_tool_error(
        self,
        context: ToolCallContext,
        error: Exception,
        elapsed_ms: int,
    ) -> None:
        """工具抛出未预期异常时触发。"""


def truncate_text(
    value: str,
    *,
    max_chars: int = 120,
) -> str:
    """截断可能过长的审计文本。"""

    if len(value) <= max_chars:
        return value

    return value[:max_chars] + "...[已截断]"


def summarize_tool_input(
    tool_input: dict[str, Any],
) -> dict[str, Any]:
    """
    生成可安全输出的参数摘要。

    不记录 write_file 的完整 content，
    避免把源代码、密钥或用户数据直接写入审计日志。
    """
    
    
    
    summary: dict[str, Any] = {
        "argument_keys": sorted(tool_input),
    }

    items = tool_input.get("items")
    if isinstance(items, list):
        summary["plan_item_count"] = len(items)

    for key in (
        "path",
        "query",
        "start_line",
        "max_lines",
    ):
        value = tool_input.get(key)

        if isinstance(value, str):
            summary[key] = truncate_text(value)
        elif value is not None:
            summary[key] = value

    content = tool_input.get("content")
    if isinstance(content, str):
        # 只记录内容长度，不记录真实正文。
        summary["content_chars"] = len(content)
    
    return summary


class ConsoleAuditHook:
    """把工具生命周期输出为结构化 JSON 日志。"""

    def before_tool(
        self,
        context: ToolCallContext,
    ) -> None:
        event = {
            "event": "tool_started",
            "tool_call_id": context.tool_call_id,
            "tool_name": context.tool_name,
            "agent_round": context.agent_round,
            "agent_name": context.agent_name,
            "arguments": summarize_tool_input(context.tool_input),
        }

        print(
            "[Hook] "
            + json.dumps(
                event,
                ensure_ascii=False,
            )
        )

    def after_tool(
        self,
        context: ToolCallContext,
        outcome: ToolCallOutcome,
    ) -> None:
        event = {
            "event": "tool_finished",
            "tool_call_id": context.tool_call_id,
            "tool_name": context.tool_name,
            "agent_round": context.agent_round,
            "agent_name": context.agent_name,
            "is_error": outcome.is_error,
            "elapsed_ms": outcome.elapsed_ms,
            # 只记录结果长度，不重复记录完整工具结果。
            "result_chars": len(outcome.result),
        }

        print(
            "[Hook] "
            + json.dumps(
                event,
                ensure_ascii=False,
            )
        )

    def on_tool_error(
        self,
        context: ToolCallContext,
        error: Exception,
        elapsed_ms: int,
    ) -> None:
        event = {
            "event": "tool_failed",
            "tool_call_id": context.tool_call_id,
            "tool_name": context.tool_name,
            "agent_round": context.agent_round,
            "agent_name": context.agent_name,
            "elapsed_ms": elapsed_ms,
            "error_type": type(error).__name__,
            # 错误消息也需要限制长度。
            "error_message": truncate_text(str(error)),
        }

        print(
            "[Hook] "
            + json.dumps(
                event,
                ensure_ascii=False,
            )
        )