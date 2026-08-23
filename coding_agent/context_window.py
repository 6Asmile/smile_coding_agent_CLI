"""兼容旧导入路径；新代码请使用 coding_agent.context 子模块。"""

from coding_agent.context.protocol import (
    AtomicMessageGroup,
    Message,
    MessageGroupKind,
    ensure_unique_ids,
    extract_block_ids,
    flatten_message_groups,
    get_message_blocks,
    group_message_history,
)
from coding_agent.context.window import (
    ContextWindowResult,
    select_message_window,
)

__all__ = [
    "AtomicMessageGroup",
    "ContextWindowResult",
    "Message",
    "MessageGroupKind",
    "ensure_unique_ids",
    "extract_block_ids",
    "flatten_message_groups",
    "get_message_blocks",
    "group_message_history",
    "select_message_window",
]
