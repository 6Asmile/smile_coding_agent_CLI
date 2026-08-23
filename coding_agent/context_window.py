"""验证并组织 Coding Agent 的消息历史。"""

from dataclasses import dataclass
from typing import Any, Literal

from coding_agent.context_metrics import (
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

@dataclass(frozen=True, slots=True)
class ContextWindowResult:
    """一次确定性上下文窗口选择结果。"""

    # 选中并恢复后的模型消息。
    messages: list[Message]

    # 原始原子组数量。
    original_group_count: int

    # 窗口保留的原子组数量。
    kept_group_count: int

    # 被窗口删除的原子组数量。
    dropped_group_count: int

    # 原始消息历史的字符数。
    original_chars: int

    # 窗口保留消息的字符数。
    kept_chars: int

    # 必须保留的内容是否已经超过预算。
    over_budget: bool

    @property
    def compacted(self) -> bool:
        """判断本次是否实际删除了历史原子组。"""

        return self.dropped_group_count > 0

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

def select_message_window(
    *,
    messages: list[Message],
    max_history_chars: int,
    min_recent_groups: int = 2,
) -> ContextWindowResult:
    """
    按字符预算选择安全的消息窗口。

    固定保留：
    1. 初始用户任务；
    2. 最近 min_recent_groups 个原子组。

    然后在预算允许的情况下，
    从近到远继续加入更早的完整原子组。
    """

    if max_history_chars < 1:
        raise ValueError(
            "上下文历史字符预算必须大于等于 1"
        )

    if min_recent_groups < 0:
        raise ValueError(
            "最少近期原子组数量不能小于 0"
        )

    groups = group_message_history(
        messages
    )

    if not groups:
        return ContextWindowResult(
            messages=[],
            original_group_count=0,
            kept_group_count=0,
            dropped_group_count=0,
            original_chars=0,
            kept_chars=0,
            over_budget=False,
        )

    first_message = groups[
        0
    ].messages[0]

    if first_message.get("role") != "user":
        raise ContextProtocolError(
            "消息历史必须以初始 user 消息开始"
        )

    group_char_counts = [
        group.char_count
        for group in groups
    ]

    original_chars = sum(
        group_char_counts
    )

    # 初始任务永远固定保留。
    selected_indices = {0}

    # 计算最近必须保留的原子组起点。
    recent_group_count = min(
        min_recent_groups,
        max(0, len(groups) - 1),
    )

    recent_start_index = (
        len(groups) - recent_group_count
    )

    for group_index in range(
        recent_start_index,
        len(groups),
    ):
        selected_indices.add(
            group_index
        )

    kept_chars = sum(
        group_char_counts[index]
        for index in selected_indices
    )

    # 从“必须保留的近期组”之前开始，
    # 按由近到远的顺序尝试加入历史组。
    optional_index = (
        recent_start_index - 1
    )

    while optional_index > 0:
        optional_chars = (
            group_char_counts[
                optional_index
            ]
        )

        if (
            kept_chars + optional_chars
            > max_history_chars
        ):
            # 采用严格的近期窗口语义：
            # 当前较近的组放不下时停止，
            # 不跳过它去选择更旧但更小的组。
            break

        selected_indices.add(
            optional_index
        )
        kept_chars += optional_chars
        optional_index -= 1

    selected_groups = [
        group
        for index, group in enumerate(
            groups
        )
        if index in selected_indices
    ]

    selected_messages = (
        flatten_message_groups(
            selected_groups
        )
    )

    # 再次分组，验证窗口没有制造孤立工具消息。
    group_message_history(
        selected_messages
    )

    kept_group_count = len(
        selected_groups
    )

    return ContextWindowResult(
        messages=selected_messages,
        original_group_count=len(groups),
        kept_group_count=kept_group_count,
        dropped_group_count=(
            len(groups) - kept_group_count
        ),
        original_chars=original_chars,
        kept_chars=kept_chars,
        over_budget=(
            kept_chars > max_history_chars
        ),
    )