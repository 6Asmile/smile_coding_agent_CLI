"""限制单轮工具结果体积并持久化超大输出。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coding_agent.context.storage import persist_tool_result
from coding_agent.workspace_tools import get_workspace_root

# 单轮所有 tool_result 的默认字符预算。
DEFAULT_TOOL_RESULT_BATCH_CHARS = 200_000

# 只有单个结果超过该阈值时，才值得写入磁盘。
DEFAULT_LARGE_RESULT_CHARS = 30_000

# 持久化后仍然放入模型上下文的预览长度。
DEFAULT_RESULT_PREVIEW_CHARS = 2_000

# 本 Harness 生成的持久化结果协议标记。
PERSISTED_RESULT_MARKER = "[Large tool result persisted]"


@dataclass(
    frozen=True,
    slots=True,
)
class ToolResultBudgetResult:
    """一次工具结果预算处理的结果。"""

    # 处理后的工具结果块。
    blocks: list[dict[str, Any]]

    # 处理前所有 tool_result 正文的总字符数。
    original_chars: int

    # 处理后所有 tool_result 正文的总字符数。
    kept_chars: int

    # 已经持久化的文件路径。
    persisted_paths: tuple[str, ...]

    # 处理后是否仍然超过批次预算。
    over_budget: bool

    @property
    def compacted(self) -> bool:
        """是否至少持久化了一个大工具结果。"""

        return bool(self.persisted_paths)


def get_tool_result_content(
    block: dict[str, Any],
) -> str | None:
    """
    取得字符串类型的 tool_result 正文。

    当前 Harness 的工具结果都是字符串。
    普通 text block 和其他结构不参与预算处理。
    """

    if block.get("type") != "tool_result":
        return None

    content = block.get("content")

    if not isinstance(content, str):
        return None

    return content


def count_tool_result_chars(
    blocks: list[dict[str, Any]],
) -> int:
    """统计一个工具批次中的结果正文字符数。"""

    total_chars = 0

    for block in blocks:
        content = get_tool_result_content(block)

        if content is not None:
            total_chars += len(content)

    return total_chars


def build_persisted_result_text(
    *,
    relative_path: str,
    original_content: str,
    preview_chars: int,
) -> str:
    """生成放回模型上下文的大结果占位文本。"""

    preview = original_content[:preview_chars]

    return (
        f"{PERSISTED_RESULT_MARKER}\n"
        f"Full output: {relative_path}\n"
        f"Original chars: {len(original_content)}\n"
        "Preview:\n"
        f"{preview}"
    )


def apply_tool_result_budget(
    *,
    blocks: list[dict[str, Any]],
    max_batch_chars: int = (DEFAULT_TOOL_RESULT_BATCH_CHARS),
    large_result_chars: int = (DEFAULT_LARGE_RESULT_CHARS),
    preview_chars: int = (DEFAULT_RESULT_PREVIEW_CHARS),
    output_directory: Path | None = None,
) -> ToolResultBudgetResult:
    """
    控制单轮工具结果的总字符数。

    策略：
    1. 复制输入块，不修改调用方原始数据；
    2. 只有批次总量超限时才处理；
    3. 从最大的工具结果开始；
    4. 只持久化超过单结果阈值的内容；
    5. 达到批次预算后停止。
    """

    if max_batch_chars < 1:
        raise ValueError("工具结果批次预算必须大于等于 1")

    if large_result_chars < 1:
        raise ValueError("大工具结果阈值必须大于等于 1")

    if preview_chars < 0:
        raise ValueError("工具结果预览字符数不能小于 0")

    active_output_directory = (
        output_directory.resolve()
        if output_directory is not None
        else (get_workspace_root() / ".task_outputs" / "tool-results").resolve()
    )

    # 只复制当前层字典。
    # 我们只会替换 content，不修改更深层结构。
    next_blocks = [dict(block) for block in blocks]

    original_chars = count_tool_result_chars(next_blocks)
    kept_chars = original_chars

    if original_chars <= max_batch_chars:
        return ToolResultBudgetResult(
            blocks=next_blocks,
            original_chars=original_chars,
            kept_chars=kept_chars,
            persisted_paths=(),
            over_budget=False,
        )

    ranked_indices = sorted(
        range(len(next_blocks)),
        key=lambda index: len(get_tool_result_content(next_blocks[index]) or ""),
        reverse=True,
    )

    persisted_paths: list[str] = []

    for block_index in ranked_indices:
        if kept_chars <= max_batch_chars:
            break

        block = next_blocks[block_index]
        content = get_tool_result_content(block)

        if content is None:
            continue

        if len(content) <= large_result_chars:
            continue

        _, relative_path = persist_tool_result(
            tool_call_id=block.get("tool_use_id"),
            content=content,
            output_directory=(active_output_directory),
            fallback_index=block_index,
        )

        replacement_content = build_persisted_result_text(
            relative_path=relative_path,
            original_content=content,
            preview_chars=preview_chars,
        )

        block["content"] = replacement_content

        kept_chars -= len(content)
        kept_chars += len(replacement_content)

        persisted_paths.append(relative_path)

    return ToolResultBudgetResult(
        blocks=next_blocks,
        original_chars=original_chars,
        kept_chars=kept_chars,
        persisted_paths=tuple(persisted_paths),
        over_budget=(kept_chars > max_batch_chars),
    )
