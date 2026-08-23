"""统计 Coding Agent 的上下文规模。"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import ceil
from typing import Any


@dataclass(frozen=True, slots=True)
class ContextStats:
    """一次模型调用前的上下文统计结果。"""

    # messages 中的消息数量。
    message_count: int

    # System Prompt 和工具 Schema 的字符数。
    static_chars: int

    # messages 历史中的字符数。
    history_chars: int

    # 静态内容与历史内容的字符总数。
    total_chars: int

    # 工具结果正文占用的字符数。
    tool_result_chars: int

    # 历史中出现的工具调用数量。
    tool_use_count: int

    # 历史中出现的工具结果数量。
    tool_result_count: int

    # 根据中英文字符粗略估算的 Token 数。
    estimated_tokens: int


def iter_string_values(
    value: Any,
) -> Iterator[str]:
    """
    递归提取对象中的字符串值。

    支持：
    1. 普通字符串；
    2. dict；
    3. list 和 tuple；
    4. Anthropic SDK 返回的 Pydantic ContentBlock。
    """

    if isinstance(value, str):
        yield value
        return

    if isinstance(value, Mapping):
        for nested_value in value.values():
            yield from iter_string_values(
                nested_value
            )
        return

    if isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_string_values(item)
        return

    # Anthropic SDK 的 TextBlock、ToolUseBlock 等对象
    # 都提供 model_dump 方法。
    model_dump = getattr(
        value,
        "model_dump",
        None,
    )

    if callable(model_dump):
        dumped_value = model_dump(
            mode="python"
        )
        yield from iter_string_values(
            dumped_value
        )


def count_string_chars(
    value: Any,
) -> int:
    """统计对象中所有字符串值的字符总数。"""

    return sum(
        len(text)
        for text in iter_string_values(value)
    )


def is_cjk_character(
    character: str,
) -> bool:
    """判断字符是否属于常见中日韩统一表意文字范围。"""

    return (
        "\u3400" <= character <= "\u4dbf"
        or "\u4e00" <= character <= "\u9fff"
        or "\uf900" <= character <= "\ufaff"
    )


def estimate_tokens(
    value: Any,
) -> int:
    """
    根据字符类型离线估算 Token 数。

    这不是模型官方 tokenizer 的精确结果：
    - 中文字符按约 1.2 Token 估算；
    - 其他字符按约 4 个字符 1 Token 估算。

    该指标适合观察增长趋势，不适合计费核算。
    """

    cjk_chars = 0
    other_chars = 0

    for text in iter_string_values(value):
        for character in text:
            if is_cjk_character(character):
                cjk_chars += 1
            else:
                other_chars += 1

    approximate_tokens = (
        cjk_chars * 1.2
        + other_chars / 4
    )

    if approximate_tokens <= 0:
        return 0

    return ceil(approximate_tokens)


def get_block_field(
    block: Any,
    field_name: str,
) -> Any:
    """
    同时读取 dict Block 和 SDK ContentBlock 的字段。

    离线测试通常使用 dict，
    在线运行时 assistant 内容来自 Anthropic SDK 对象。
    """

    if isinstance(block, Mapping):
        return block.get(field_name)

    return getattr(
        block,
        field_name,
        None,
    )


def collect_tool_stats(
    messages: list[dict[str, Any]],
) -> tuple[int, int, int]:
    """
    统计工具请求数、工具结果数和工具结果正文大小。

    返回：
    tool_use_count,
    tool_result_count,
    tool_result_chars
    """

    tool_use_count = 0
    tool_result_count = 0
    tool_result_chars = 0

    for message in messages:
        content = message.get("content")

        if not isinstance(content, list):
            continue

        for block in content:
            block_type = get_block_field(
                block,
                "type",
            )

            if block_type == "tool_use":
                tool_use_count += 1

            elif block_type == "tool_result":
                tool_result_count += 1

                result_content = get_block_field(
                    block,
                    "content",
                )

                tool_result_chars += (
                    count_string_chars(
                        result_content
                    )
                )

    return (
        tool_use_count,
        tool_result_count,
        tool_result_chars,
    )


def collect_context_stats(
    *,
    messages: list[dict[str, Any]],
    system_prompt: str,
    tools: list[dict[str, Any]],
) -> ContextStats:
    """收集一次模型调用前的完整上下文统计。"""

    static_content = {
        "system_prompt": system_prompt,
        "tools": tools,
    }

    static_chars = count_string_chars(
        static_content
    )
    history_chars = count_string_chars(
        messages
    )
    total_chars = (
        static_chars + history_chars
    )

    (
        tool_use_count,
        tool_result_count,
        tool_result_chars,
    ) = collect_tool_stats(messages)

    estimated_tokens = estimate_tokens(
        {
            "static_content": static_content,
            "messages": messages,
        }
    )

    return ContextStats(
        message_count=len(messages),
        static_chars=static_chars,
        history_chars=history_chars,
        total_chars=total_chars,
        tool_result_chars=tool_result_chars,
        tool_use_count=tool_use_count,
        tool_result_count=tool_result_count,
        estimated_tokens=estimated_tokens,
    )


def format_context_stats(
    *,
    agent_name: str,
    stats: ContextStats,
) -> str:
    """把上下文统计格式化成一行可读日志。"""

    return (
        "[Context] "
        f"agent={agent_name} "
        f"messages={stats.message_count} "
        f"static_chars={stats.static_chars} "
        f"history_chars={stats.history_chars} "
        f"tool_result_chars={stats.tool_result_chars} "
        f"tool_uses={stats.tool_use_count} "
        f"tool_results={stats.tool_result_count} "
        f"estimated_tokens≈{stats.estimated_tokens}"
    )