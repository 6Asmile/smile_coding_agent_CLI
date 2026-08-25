"""为 Goal evaluator 构造只读、有界的对话证据。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from coding_agent.goals.errors import GoalValidationError

DEFAULT_GOAL_TRANSCRIPT_CHARACTERS = 24_000
TRANSCRIPT_OMISSION_MARKER = "\n\n...[中间内容已省略]...\n\n"


def _block_value(block: Any, name: str, default: Any = None) -> Any:
    if isinstance(block, Mapping):
        return block.get(name, default)
    return getattr(block, name, default)


def _plain_content(content: Any) -> str:
    """只呈现可核验文本和工具事实，不暴露模型隐藏推理。"""

    if isinstance(content, str):
        return content
    if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
        return str(content)

    rendered: list[str] = []
    for block in content:
        block_type = _block_value(block, "type")
        if block_type == "text":
            text = _block_value(block, "text", "")
            if isinstance(text, str) and text:
                rendered.append(text)
        elif block_type == "tool_use":
            name = _block_value(block, "name", "unknown")
            arguments = _block_value(block, "input", {})
            rendered.append(
                "[工具调用 "
                f"{name} "
                f"{json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)}]"
            )
        elif block_type == "tool_result":
            result = _block_value(block, "content", "")
            is_error = _block_value(block, "is_error", False)
            label = "工具错误" if is_error else "工具结果"
            rendered.append(f"[{label}]\n{_plain_content(result)}")

    return "\n".join(rendered)


def render_goal_transcript(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_characters: int = DEFAULT_GOAL_TRANSCRIPT_CHARACTERS,
) -> str:
    """
    把消息历史转换成 evaluator 可读的证据快照。

    超限时同时保留开头和结尾：开头提供原始目标，结尾提供最近执行证据；
    中间内容用显式标记替代，避免静默丢失造成 evaluator 误判。
    函数只读取 messages，不修改调用方的列表或 Block。
    """

    if type(max_characters) is not int:
        raise GoalValidationError("Goal transcript 字符上限必须是整数")
    if max_characters <= len(TRANSCRIPT_OMISSION_MARKER) + 2:
        raise GoalValidationError("Goal transcript 字符上限过小")

    rendered_messages: list[str] = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise GoalValidationError("Goal transcript message 必须是映射对象")
        role = message.get("role", "unknown")
        if not isinstance(role, str):
            role = "unknown"
        rendered_messages.append(f"{role.upper()}:\n{_plain_content(message.get('content', ''))}")

    full_transcript = "\n\n".join(rendered_messages)
    if len(full_transcript) <= max_characters:
        return full_transcript

    available = max_characters - len(TRANSCRIPT_OMISSION_MARKER)
    # 原始目标通常在头部，最新工具证据通常在尾部，因此尾部预算略高。
    head_characters = available * 2 // 5
    tail_characters = available - head_characters
    return (
        full_transcript[:head_characters]
        + TRANSCRIPT_OMISSION_MARKER
        + full_transcript[-tail_characters:]
    )
