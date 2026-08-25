"""Coding Agent 工具执行 Hooks。"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

# 防止单次用户任务异常巨大，直接占满模型上下文。
MAX_USER_PROMPT_CHARS = 20_000
# 同一根任务中完全相同的文件区间最多允许读取两次。
# 第二次用于模型在压缩后进行一次必要复核；第三次起属于明显的路径震荡。
MAX_IDENTICAL_READ_CALLS = 2


class HookEvent(StrEnum):
    """Coding Agent 当前支持的生命周期事件。"""

    # 用户提交任务之后、进入模型循环之前触发。
    USER_PROMPT_SUBMIT = "UserPromptSubmit"

    # 工具 Handler 真正执行之前触发。
    PRE_TOOL_USE = "PreToolUse"

    # 工具正常返回结果之后触发。
    POST_TOOL_USE = "PostToolUse"

    # 工具执行发生未预期异常时触发。
    TOOL_ERROR = "ToolError"

    # Agent 准备返回最终答案时触发。
    STOP = "Stop"


@dataclass(frozen=True, slots=True)
class HookResult:
    """一次 Hook 链执行后的控制结果。"""

    # True 表示当前生命周期动作不能继续。
    blocked: bool = False

    # blocked=True 时必须说明原因，供日志和模型理解。
    reason: str = ""


@dataclass(frozen=True, slots=True)
class UserPromptContext:
    """用户任务进入 Agent 运行时的上下文。"""

    prompt: str
    agent_name: str = "main-agent"


@dataclass(frozen=True, slots=True)
class StopContext:
    """Agent 准备返回最终答案时的上下文。"""

    final_text: str
    agent_round: int

    # True 表示工具预算已经耗尽，
    # 当前答案来自不可继续调用工具的强制总结轮。
    forced: bool = False

    agent_name: str = "main-agent"


# 不同事件携带的参数不同：
# PreToolUse 接收 ToolCallContext，
# PostToolUse 还会接收 ToolCallOutcome，
# ToolError 还会接收 Exception 和 elapsed_ms。
HookHandler = Callable[..., HookResult | None]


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


class HookRegistry:
    """保存并按注册顺序触发生命周期 Hooks。"""

    def __init__(self) -> None:
        # 每一种事件都对应一个有序 Handler 列表。
        self._handlers: dict[
            HookEvent,
            list[HookHandler],
        ] = {event: [] for event in HookEvent}

    def register(
        self,
        event: HookEvent,
        handler: HookHandler,
    ) -> None:
        """为指定生命周期事件注册一个 Handler。"""

        self._handlers[event].append(handler)

    def handlers_for(
        self,
        event: HookEvent,
    ) -> tuple[HookHandler, ...]:
        """返回指定事件的只读 Handler 快照。

        Harness 只使用这个接口检查不可替换的安全 Hook 是否已经安装，
        不把内部可变列表暴露给调用方。
        """

        return tuple(self._handlers[event])

    def trigger(
        self,
        event: HookEvent,
        *args: Any,
        **kwargs: Any,
    ) -> HookResult:
        """
        按注册顺序执行指定事件的全部 Handler。

        任意 Handler 返回 blocked=True 后立即停止后续处理，
        避免被拒绝的操作继续进入其他控制逻辑或真实 Handler。
        """

        for handler in self._handlers[event]:
            result = handler(*args, **kwargs)

            # 审计等观察型 Hook 可以不返回控制结果。
            if result is None:
                continue

            if not isinstance(result, HookResult):
                raise TypeError("Hook Handler 必须返回 HookResult 或 None")

            if result.blocked:
                return result

        # 没有 Hook 阻止当前事件。
        return HookResult()


class UserPromptValidationHook:
    """校验进入 Agent 的用户任务。"""

    def on_user_prompt_submit(
        self,
        context: UserPromptContext,
    ) -> HookResult | None:
        """拒绝空任务或异常巨大的任务。"""

        normalized_prompt = context.prompt.strip()

        if not normalized_prompt:
            return HookResult(
                blocked=True,
                reason="用户任务不能为空",
            )

        if len(normalized_prompt) > MAX_USER_PROMPT_CHARS:
            return HookResult(
                blocked=True,
                reason=(
                    f"用户任务超过最大长度：{len(normalized_prompt)} > {MAX_USER_PROMPT_CHARS}"
                ),
            )

        return None


@dataclass(slots=True)
class RepeatedReadGuardHook:
    """阻止主 Agent 在同一根任务中反复读取完全相同的文件区间。"""

    max_identical_reads: int = MAX_IDENTICAL_READ_CALLS
    _counts: dict[tuple[str, int, int], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.max_identical_reads) is not int or self.max_identical_reads < 1:
            raise ValueError("重复读取上限必须是正整数")

    def before_tool(self, context: ToolCallContext) -> HookResult | None:
        if context.tool_name != "read_file":
            return None

        path = context.tool_input.get("path")
        if not isinstance(path, str) or not path.strip():
            # 畸形参数继续交给统一 Schema 校验，不在这里改变错误语义。
            return None

        start_line = context.tool_input.get("start_line", 1)
        max_lines = context.tool_input.get("max_lines", 200)
        if type(start_line) is not int or type(max_lines) is not int:
            return None

        signature = (path.strip().replace("\\", "/"), start_line, max_lines)
        previous_count = self._counts.get(signature, 0)
        if previous_count >= self.max_identical_reads:
            return HookResult(
                blocked=True,
                reason=(
                    "重复读取门禁：当前根任务已经读取相同文件区间 "
                    f"{previous_count} 次：path={signature[0]}, "
                    f"start_line={start_line}, max_lines={max_lines}。"
                    "请复用已有证据、读取尚未覆盖的区间，或开始完成当前任务。"
                ),
            )

        self._counts[signature] = previous_count + 1
        return None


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

    def on_user_prompt_submit(
        self,
        context: UserPromptContext,
    ) -> None:
        """记录用户任务进入 Agent 的事件。"""

        event = {
            "event": "user_prompt_submitted",
            "agent_name": context.agent_name,
            # 只记录长度，不记录完整用户任务。
            "prompt_chars": len(context.prompt),
        }

        print(
            "[Hook] "
            + json.dumps(
                event,
                ensure_ascii=False,
            )
        )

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

    def on_stop(
        self,
        context: StopContext,
    ) -> None:
        """记录 Agent 准备结束的事件。"""

        event = {
            "event": "agent_stopping",
            "agent_name": context.agent_name,
            "agent_round": context.agent_round,
            "forced": context.forced,
            # 不重复输出完整答案，只记录字符数。
            "final_text_chars": len(context.final_text),
        }

        print(
            "[Hook] "
            + json.dumps(
                event,
                ensure_ascii=False,
            )
        )


def create_default_hook_registry() -> HookRegistry:
    """创建默认生命周期 Hook Registry。"""

    registry = HookRegistry()
    console_audit_hook = ConsoleAuditHook()
    user_prompt_validation_hook = UserPromptValidationHook()

    # 先记录任务进入事件，再执行输入校验。
    registry.register(
        HookEvent.USER_PROMPT_SUBMIT,
        console_audit_hook.on_user_prompt_submit,
    )
    registry.register(
        HookEvent.USER_PROMPT_SUBMIT,
        user_prompt_validation_hook.on_user_prompt_submit,
    )

    registry.register(
        HookEvent.PRE_TOOL_USE,
        console_audit_hook.before_tool,
    )
    registry.register(
        HookEvent.POST_TOOL_USE,
        console_audit_hook.after_tool,
    )
    registry.register(
        HookEvent.TOOL_ERROR,
        console_audit_hook.on_tool_error,
    )

    registry.register(
        HookEvent.STOP,
        console_audit_hook.on_stop,
    )

    return registry
