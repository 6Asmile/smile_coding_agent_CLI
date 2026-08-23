"""缩短模型已经消费过的旧工具结果。"""

from dataclasses import dataclass
from typing import Any

from coding_agent.context.tool_budget import (
    PERSISTED_RESULT_MARKER,
    get_tool_result_content,
)

# 已经被模型消费的工具结果中，最近几个仍保留完整内容。
DEFAULT_KEEP_RECENT_TOOL_RESULTS = 3

# 旧工具结果短于或等于该长度时，直接保留更划算。
DEFAULT_MICRO_RESULT_MIN_CHARS = 120


@dataclass(
    frozen=True,
    slots=True,
)
class MicroCompactResult:
    """一次旧工具结果微压缩的结果。"""

    # 微压缩后的消息历史。
    messages: list[dict[str, Any]]

    # 历史中全部工具结果数量。
    tool_result_count: int

    # 尚未被模型消费的工具结果数量。
    unseen_result_count: int

    # 已经被模型消费的工具结果数量。
    consumed_result_count: int

    # 实际被替换成占位符的工具结果数量。
    shortened_result_count: int

    # 微压缩前全部工具结果正文字符数。
    original_tool_result_chars: int

    # 微压缩后全部工具结果正文字符数。
    kept_tool_result_chars: int

    @property
    def compacted(self) -> bool:
        """是否至少缩短了一个旧工具结果。"""

        return self.shortened_result_count > 0


def copy_messages_for_compaction(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    复制压缩阶段会修改的消息结构。

    SDK 的 ToolUseBlock 等只读对象保持原引用；
    本 Harness 生成的 dict Content Block 复制一层，
    防止压缩函数修改调用方的原始 messages。
    """

    copied_messages: list[dict[str, Any]] = []

    for message in messages:
        copied_message = dict(message)
        content = message.get("content")

        if isinstance(content, (list, tuple)):
            copied_message["content"] = [
                (
                    dict(block)
                    if isinstance(block, dict)
                    else block
                )
                for block in content
            ]

        copied_messages.append(copied_message)

    return copied_messages


def find_tool_result_positions(
    messages: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    """按历史顺序返回全部 dict 型工具结果位置。"""

    positions: list[tuple[int, int]] = []

    for message_index, message in enumerate(messages):
        if message.get("role") != "user":
            continue

        content = message.get("content")

        if not isinstance(content, (list, tuple)):
            continue

        for block_index, block in enumerate(content):
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
            ):
                positions.append(
                    (
                        message_index,
                        block_index,
                    )
                )

    return positions


def find_unseen_tool_result_positions(
    messages: list[dict[str, Any]],
) -> set[tuple[int, int]]:
    """
    找到最新 assistant 消息之后产生的工具结果。

    这些结果还没有被下一轮模型消费，
    因此 Micro Compact 必须完整保留。
    """

    last_assistant_index = -1

    for message_index in range(
        len(messages) - 1,
        -1,
        -1,
    ):
        if (
            messages[message_index].get("role")
            == "assistant"
        ):
            last_assistant_index = message_index
            break

    return {
        position
        for position in find_tool_result_positions(
            messages
        )
        if position[0] > last_assistant_index
    }


def extract_persisted_result_path(
    content: str,
) -> str | None:
    """
    从本 Harness 生成的大结果占位中提取恢复路径。

    普通工具输出即使包含“Full output:”字样，
    也不能被当作可信的内部持久化记录。
    """

    lines = content.splitlines()

    if (
        not lines
        or lines[0].strip()
        != PERSISTED_RESULT_MARKER
    ):
        return None

    for line in lines[1:]:
        if line.startswith("Full output: "):
            persisted_path = line.removeprefix(
                "Full output: "
            ).strip()

            if persisted_path:
                return persisted_path

    return None


def build_micro_compact_placeholder(
    *,
    original_content: str,
) -> str:
    """生成旧工具结果的短占位文本。"""

    persisted_path = extract_persisted_result_path(
        original_content
    )

    if persisted_path is not None:
        return (
            "[Earlier tool result saved at "
            f"{persisted_path}]"
        )

    return "[Earlier tool result omitted.]"


def count_history_tool_result_chars(
    messages: list[dict[str, Any]],
) -> int:
    """统计完整消息历史中的工具结果字符数。"""

    total_chars = 0

    for message_index, block_index in (
        find_tool_result_positions(messages)
    ):
        content = messages[
            message_index
        ].get("content")

        if not isinstance(content, (list, tuple)):
            continue

        block = content[block_index]
        block_content = get_tool_result_content(
            block
        )

        if block_content is not None:
            total_chars += len(block_content)

    return total_chars


def apply_micro_compact(
    *,
    messages: list[dict[str, Any]],
    keep_recent_results: int = (
        DEFAULT_KEEP_RECENT_TOOL_RESULTS
    ),
    minimum_result_chars: int = (
        DEFAULT_MICRO_RESULT_MIN_CHARS
    ),
) -> MicroCompactResult:
    """
    缩短模型已经消费过的旧工具结果。

    规则：
    1. 不修改调用方原始 messages；
    2. 尚未被模型看到的工具结果全部保留；
    3. 已消费结果中最近几个保持完整；
    4. 更早且较长的结果替换成短占位；
    5. 如果完整内容已经持久化，则保留恢复路径。
    """

    if keep_recent_results < 0:
        raise ValueError(
            "最近工具结果保留数量不能小于 0"
        )

    if minimum_result_chars < 0:
        raise ValueError(
            "Micro Compact 最小字符数不能小于 0"
        )

    next_messages = copy_messages_for_compaction(
        messages
    )

    all_positions = find_tool_result_positions(
        next_messages
    )

    unseen_positions = (
        find_unseen_tool_result_positions(
            next_messages
        )
    )

    consumed_positions = [
        position
        for position in all_positions
        if position not in unseen_positions
    ]

    # keep_recent_results 为 0 时，不能使用：
    # consumed_positions[:-0]
    # 因为 Python 中 [:-0] 等价于 [:0]，会得到空列表。
    if keep_recent_results == 0:
        candidate_positions = consumed_positions
    else:
        candidate_positions = consumed_positions[
            :-keep_recent_results
        ]

    original_tool_result_chars = (
        count_history_tool_result_chars(
            next_messages
        )
    )

    shortened_result_count = 0

    for message_index, block_index in (
        candidate_positions
    ):
        content_blocks = next_messages[
            message_index
        ].get("content")

        if not isinstance(
            content_blocks,
            list,
        ):
            continue

        block = content_blocks[block_index]
        original_content = get_tool_result_content(
            block
        )

        if original_content is None:
            continue

        if (
            len(original_content)
            <= minimum_result_chars
        ):
            continue

        replacement = (
            build_micro_compact_placeholder(
                original_content=original_content,
            )
        )

        # 如果异常配置导致占位符并不更短，
        # 就没有压缩价值，不进行替换。
        if len(replacement) >= len(original_content):
            continue

        block["content"] = replacement
        shortened_result_count += 1

    kept_tool_result_chars = (
        count_history_tool_result_chars(
            next_messages
        )
    )

    return MicroCompactResult(
        messages=next_messages,
        tool_result_count=len(all_positions),
        unseen_result_count=len(
            unseen_positions
        ),
        consumed_result_count=len(
            consumed_positions
        ),
        shortened_result_count=(
            shortened_result_count
        ),
        original_tool_result_chars=(
            original_tool_result_chars
        ),
        kept_tool_result_chars=(
            kept_tool_result_chars
        ),
    )
