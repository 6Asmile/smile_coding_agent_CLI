"""统一编排 Coding Agent 的上下文压缩策略。"""

from dataclasses import dataclass
from pathlib import Path

from coding_agent.context.micro import (
    DEFAULT_KEEP_RECENT_TOOL_RESULTS,
    DEFAULT_MICRO_RESULT_MIN_CHARS,
    apply_micro_compact,
)
from coding_agent.context.snip import (
    DEFAULT_SNIP_HEAD_MESSAGES,
    DEFAULT_SNIP_MAX_MESSAGES,
    apply_snip_compact,
)
from coding_agent.context.summary import (
    DEFAULT_SUMMARY_INPUT_CHARS,
    DEFAULT_SUMMARY_MAX_TOKENS,
    SummaryGenerator,
    apply_summary_compact,
    serialize_message_history,
)

# 主动摘要阈值。
#
# 当前先按字符数触发，后续再根据具体模型的上下文窗口，
# 改为基于 Token 使用率的阈值。
DEFAULT_ACTIVE_SUMMARY_TRIGGER_CHARS = 50_000


@dataclass(
    frozen=True,
    slots=True,
)
class ContextPipelineResult:
    """一次上下文压缩流水线的执行结果。"""

    # 最终交给模型的消息。
    messages: list[dict]

    # 实际执行过的压缩动作。
    # 可能包含 micro、summary 或 snip。
    actions: tuple[str, ...]

    # 流水线执行前的历史字符数。
    original_chars: int

    # 流水线执行后的历史字符数。
    kept_chars: int

    # 本轮是否执行了模型摘要。
    summary_compacted: bool

    # 历史归档文件路径。
    transcript_paths: tuple[str, ...]

    @property
    def compacted(self) -> bool:
        """判断本轮是否发生过实际压缩。"""

        return bool(self.actions)


def apply_context_pipeline(
    *,
    messages: list[dict],
    active_request: str,
    summary_generator: SummaryGenerator | None = None,
    force_summary: bool = False,
    active_summary_trigger_chars: int = (DEFAULT_ACTIVE_SUMMARY_TRIGGER_CHARS),
    summary_input_chars: int = (DEFAULT_SUMMARY_INPUT_CHARS),
    summary_max_tokens: int = (DEFAULT_SUMMARY_MAX_TOKENS),
    snip_max_messages: int = (DEFAULT_SNIP_MAX_MESSAGES),
    snip_head_messages: int = (DEFAULT_SNIP_HEAD_MESSAGES),
    keep_recent_tool_results: int = (DEFAULT_KEEP_RECENT_TOOL_RESULTS),
    micro_result_min_chars: int = (DEFAULT_MICRO_RESULT_MIN_CHARS),
    transcript_directory: Path | None = None,
) -> ContextPipelineResult:
    """
    按固定顺序执行上下文压缩策略。

    执行顺序：
    1. Micro Compact；
    2. 达到阈值时执行 Summary Compact；
    3. 未执行 Summary 时，根据消息数量执行 Snip Compact。
    """

    if active_summary_trigger_chars < 1:
        raise ValueError("主动摘要字符阈值必须大于等于 1")

    original_chars = len(serialize_message_history(messages))

    actions: list[str] = []
    transcript_paths: list[str] = []

    # Micro Compact 是低成本确定性操作，
    # 优先缩短模型已经消费过的旧工具结果。
    micro_result = apply_micro_compact(
        messages=messages,
        keep_recent_results=(keep_recent_tool_results),
        minimum_result_chars=(micro_result_min_chars),
    )

    current_messages = micro_result.messages

    if micro_result.compacted:
        actions.append("micro")

    current_chars = len(serialize_message_history(current_messages))

    should_summary = force_summary or current_chars >= active_summary_trigger_chars

    if should_summary:
        if summary_generator is None:
            raise RuntimeError("上下文需要执行摘要压缩，但没有提供摘要生成器")

        summary_result = apply_summary_compact(
            messages=current_messages,
            active_request=active_request,
            summary_generator=summary_generator,
            max_input_chars=summary_input_chars,
            max_summary_tokens=summary_max_tokens,
            transcript_directory=(transcript_directory),
        )

        current_messages = summary_result.messages
        actions.append("summary")
        transcript_paths.append(summary_result.transcript_path)

        return ContextPipelineResult(
            messages=current_messages,
            actions=tuple(actions),
            original_chars=original_chars,
            kept_chars=len(serialize_message_history(current_messages)),
            summary_compacted=True,
            transcript_paths=tuple(transcript_paths),
        )

    # 没有执行摘要时，才用 Snip 控制消息数量。
    snip_result = apply_snip_compact(
        messages=current_messages,
        max_messages=snip_max_messages,
        head_messages=snip_head_messages,
        transcript_directory=(transcript_directory),
    )

    current_messages = snip_result.messages

    if snip_result.compacted:
        actions.append("snip")

        if snip_result.transcript_path:
            transcript_paths.append(snip_result.transcript_path)

    return ContextPipelineResult(
        messages=current_messages,
        actions=tuple(actions),
        original_chars=original_chars,
        kept_chars=len(serialize_message_history(current_messages)),
        summary_compacted=False,
        transcript_paths=tuple(transcript_paths),
    )
