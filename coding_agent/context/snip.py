"""按原子消息组归档旧历史的确定性 Snip Compact。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coding_agent.context.protocol import (
    AtomicMessageGroup,
    flatten_message_groups,
    group_message_history,
)
from coding_agent.context.storage import write_transcript

# 当历史消息超过该数量时，启动确定性归档裁剪。
DEFAULT_SNIP_MAX_MESSAGES = 50

# 归档时至少保留最前面的消息数量。
DEFAULT_SNIP_HEAD_MESSAGES = 3


@dataclass(
    frozen=True,
    slots=True,
)
class SnipCompactResult:
    """一次确定性历史归档裁剪的结果。"""

    # 裁剪后交给后续阶段处理的消息。
    messages: list[dict[str, Any]]

    # 裁剪前的消息数量。
    original_message_count: int

    # 裁剪后实际保留的消息数量，包含归档标记。
    kept_message_count: int

    # 被移动到 transcript 的消息数量。
    archived_message_count: int

    # 完整历史归档文件路径；没有发生裁剪时为 None。
    transcript_path: str | None

    @property
    def compacted(self) -> bool:
        """本次是否真正归档了历史消息。"""

        return self.transcript_path is not None


def find_head_group_end(
    *,
    groups: list[AtomicMessageGroup],
    minimum_message_count: int,
) -> int:
    """
    找到头部保留区域的结束下标。

    返回值使用 Python 切片语义：
    groups[:返回值] 是应该保留的头部原子组。
    """

    kept_message_count = 0

    for group_index, group in enumerate(groups):
        kept_message_count += group.message_count

        if kept_message_count >= minimum_message_count:
            return group_index + 1

    return len(groups)


def find_tail_group_start(
    *,
    groups: list[AtomicMessageGroup],
    maximum_message_count: int,
) -> int:
    """
    在最大消息容量内选择连续的近期原子组。

    与头部选择不同：
    头部采用“至少保留”语义；
    尾部采用“最多容纳”语义。

    返回值满足：
        groups[返回值:] 是能够完整放入剩余容量的
        最近原子消息组。
    """

    if maximum_message_count < 0:
        raise ValueError("尾部最大消息容量不能小于 0")

    kept_message_count = 0
    tail_group_start = len(groups)

    for group_index in range(
        len(groups) - 1,
        -1,
        -1,
    ):
        group_message_count = groups[group_index].message_count

        # 当前原子组必须整体加入。
        # 如果整体加入会超过容量，就在此停止，
        # 不能只保留 tool_use 或 tool_result 的一半。
        if kept_message_count + group_message_count > maximum_message_count:
            break

        kept_message_count += group_message_count
        tail_group_start = group_index

    return tail_group_start


def apply_snip_compact(
    *,
    messages: list[dict[str, Any]],
    max_messages: int = DEFAULT_SNIP_MAX_MESSAGES,
    head_messages: int = DEFAULT_SNIP_HEAD_MESSAGES,
    transcript_directory: Path | None = None,
) -> SnipCompactResult:
    """
    归档消息历史的旧中间部分。

    策略：
    1. 未超过最大消息数时原样返回；
    2. 先把消息转换成不可拆分的原子组；
    3. 保留最前面的任务背景；
    4. 保留最近的执行过程；
    5. 把中间历史完整写入 transcript；
    6. 在活跃上下文中插入归档位置标记。
    """

    if max_messages < 3:
        raise ValueError("Snip 最大消息数必须大于等于 3")

    if head_messages < 1:
        raise ValueError("Snip 头部保留消息数必须大于等于 1")

    if head_messages > max_messages - 2:
        raise ValueError("Snip 头部消息数必须为归档标记和近期消息留出至少两个位置")

    original_message_count = len(messages)

    if original_message_count <= max_messages:
        return SnipCompactResult(
            messages=list(messages),
            original_message_count=original_message_count,
            kept_message_count=original_message_count,
            archived_message_count=0,
            transcript_path=None,
        )

    # 此函数同时负责验证 tool_use/tool_result 协议。
    groups = group_message_history(messages)

    head_group_end = find_head_group_end(
        groups=groups,
        minimum_message_count=head_messages,
    )

    actual_head_message_count = sum(group.message_count for group in groups[:head_group_end])

    # 最终结构：
    # 头部原子组 + 一条归档标记 + 尾部原子组。
    archive_marker_message_count = 1

    tail_message_budget = max_messages - actual_head_message_count - archive_marker_message_count

    tail_group_start = find_tail_group_start(
        groups=groups,
        maximum_message_count=tail_message_budget,
    )

    # 如果头部和尾部已经重叠，
    # 说明当前原子组结构不允许安全删除中间区域。
    if head_group_end >= tail_group_start:
        return SnipCompactResult(
            messages=list(messages),
            original_message_count=original_message_count,
            kept_message_count=original_message_count,
            archived_message_count=0,
            transcript_path=None,
        )

    head_groups = groups[:head_group_end]
    archived_groups = groups[head_group_end:tail_group_start]
    tail_groups = groups[tail_group_start:]

    archived_message_count = sum(group.message_count for group in archived_groups)

    _, display_path = write_transcript(
        messages=messages,
        transcript_directory=transcript_directory,
    )

    archive_marker = {
        "role": "user",
        "content": (f"[{archived_message_count} 条旧消息已归档，完整历史位于 {display_path}]"),
    }

    next_messages = [
        *flatten_message_groups(head_groups),
        archive_marker,
        *flatten_message_groups(tail_groups),
    ]

    return SnipCompactResult(
        messages=next_messages,
        original_message_count=original_message_count,
        kept_message_count=len(next_messages),
        archived_message_count=archived_message_count,
        transcript_path=display_path,
    )
