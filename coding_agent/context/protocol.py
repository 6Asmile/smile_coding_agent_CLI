"""验证消息协议并组织不可拆分的原子消息组。"""

from dataclasses import dataclass
from typing import Any, Literal

from coding_agent.context.metrics import (
    count_string_chars,
    get_block_field,
)
from coding_agent.errors import ContextProtocolError

# 当前项目中的模型消息结构。
Message = dict[str, Any]

# 普通单消息，或者一次完整工具交互。
MessageGroupKind = Literal[
    "single",
    "tool_exchange",
]


@dataclass(frozen=True, slots=True)
class AtomicMessageGroup:
    """
    一个不可拆分的上下文消息组。

    tool_exchange 必须同时包含：
    1. assistant tool_use；
    2. 紧随其后的 user tool_result。
    """

    kind: MessageGroupKind
    messages: tuple[Message, ...]

    @property
    def message_count(self) -> int:
        """返回当前原子组包含的消息数。"""

        return len(self.messages)


    @property
    def char_count(self) -> int:
        """返回当前原子组的近似字符数。"""

        return count_string_chars(
            self.messages
        )


def get_message_blocks(
    message: Message,
) -> list[Any] | tuple[Any, ...]:
    """取得消息中的结构化 Content Block。"""

    content = message.get("content")

    if isinstance(content, (list, tuple)):
        return content

    return []


def extract_block_ids(
    *,
    message: Message,
    block_type: str,
    id_field: str,
) -> list[str]:
    """提取指定类型 Content Block 的调用 ID。"""

    block_ids: list[str] = []

    for block in get_message_blocks(message):
        current_type = get_block_field(
            block,
            "type",
        )

        if current_type != block_type:
            continue

        block_id = get_block_field(
            block,
            id_field,
        )

        if (
            not isinstance(block_id, str)
            or not block_id.strip()
        ):
            raise ContextProtocolError(
                f"{block_type} 缺少有效的 "
                f"{id_field}"
            )

        block_ids.append(block_id)

    return block_ids


def ensure_unique_ids(
    *,
    block_ids: list[str],
    block_type: str,
) -> None:
    """禁止一条消息中出现重复调用 ID。"""

    if len(block_ids) != len(set(block_ids)):
        raise ContextProtocolError(
            f"{block_type} 包含重复调用 ID"
        )


def group_message_history(
    messages: list[Message],
) -> list[AtomicMessageGroup]:
    """
    验证消息工具协议，并生成原子消息组。

    规则：
    1. 普通消息单独成为一个组；
    2. assistant tool_use 必须和下一条 user tool_result 成组；
    3. tool_use 与 tool_result 的 ID 集合必须完全一致；
    4. 不允许孤立的 tool_result。
    """

    groups: list[AtomicMessageGroup] = []
    message_index = 0

    while message_index < len(messages):
        message = messages[message_index]
        role = message.get("role")

        tool_use_ids = extract_block_ids(
            message=message,
            block_type="tool_use",
            id_field="id",
        )
        tool_result_ids = extract_block_ids(
            message=message,
            block_type="tool_result",
            id_field="tool_use_id",
        )

        ensure_unique_ids(
            block_ids=tool_use_ids,
            block_type="tool_use",
        )
        ensure_unique_ids(
            block_ids=tool_result_ids,
            block_type="tool_result",
        )

        # 当前消息出现 tool_result，
        # 说明它没有与前一条 tool_use 一起被消费。
        if tool_result_ids:
            raise ContextProtocolError(
                "发现孤立的 tool_result："
                f"{tool_result_ids}"
            )

        if not tool_use_ids:
            groups.append(
                AtomicMessageGroup(
                    kind="single",
                    messages=(message,),
                )
            )
            message_index += 1
            continue

        if role != "assistant":
            raise ContextProtocolError(
                "tool_use 必须出现在 "
                "assistant 消息中"
            )

        result_index = message_index + 1

        if result_index >= len(messages):
            raise ContextProtocolError(
                "assistant tool_use 后缺少 "
                "user tool_result"
            )

        result_message = messages[
            result_index
        ]

        if result_message.get("role") != "user":
            raise ContextProtocolError(
                "assistant tool_use 后必须紧跟 "
                "user tool_result"
            )

        matching_result_ids = extract_block_ids(
            message=result_message,
            block_type="tool_result",
            id_field="tool_use_id",
        )

        ensure_unique_ids(
            block_ids=matching_result_ids,
            block_type="tool_result",
        )

        if not matching_result_ids:
            raise ContextProtocolError(
                "assistant tool_use 后的 user "
                "消息不包含 tool_result"
            )

        if set(tool_use_ids) != set(
            matching_result_ids
        ):
            raise ContextProtocolError(
                "tool_use 与 tool_result "
                "调用 ID 不匹配："
                f"tool_use={tool_use_ids}，"
                f"tool_result={matching_result_ids}"
            )

        groups.append(
            AtomicMessageGroup(
                kind="tool_exchange",
                messages=(
                    message,
                    result_message,
                ),
            )
        )

        # 一次性跳过 tool_use 和 tool_result。
        message_index += 2

    return groups


def flatten_message_groups(
    groups: list[AtomicMessageGroup],
) -> list[Message]:
    """把原子消息组恢复成模型 API 所需的消息列表。"""

    return [
        message
        for group in groups
        for message in group.messages
    ]
