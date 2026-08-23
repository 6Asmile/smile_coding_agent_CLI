"""按字符预算选择保持工具协议完整的消息窗口。"""

from dataclasses import dataclass

from coding_agent.context.protocol import (
    Message,
    flatten_message_groups,
    group_message_history,
)
from coding_agent.errors import ContextProtocolError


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
