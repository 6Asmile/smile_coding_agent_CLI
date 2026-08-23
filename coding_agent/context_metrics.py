"""兼容旧导入路径；新代码请使用 coding_agent.context.metrics。"""

from coding_agent.context.metrics import (
    ContextStats,
    collect_context_stats,
    collect_tool_stats,
    count_string_chars,
    estimate_tokens,
    format_context_stats,
    get_block_field,
    is_cjk_character,
    iter_string_values,
)

__all__ = [
    "ContextStats",
    "collect_context_stats",
    "collect_tool_stats",
    "count_string_chars",
    "estimate_tokens",
    "format_context_stats",
    "get_block_field",
    "is_cjk_character",
    "iter_string_values",
]
