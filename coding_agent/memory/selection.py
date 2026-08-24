"""编排 Memory 的模型选择与关键词降级策略。"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Protocol

from coding_agent.memory.index import MemoryIndexEntry
from coding_agent.memory.recall import (
    MAX_SELECTED_MEMORIES,
    select_memories_by_keywords,
)


class MemoryModelSelector(Protocol):
    """定义 Memory 模型选择器需要满足的最小协议。"""

    def __call__(
        self,
        *,
        query: str,
        catalog: tuple[MemoryIndexEntry, ...],
        limit: int,
    ) -> str:
        """
        返回模型生成的原始 JSON 文本。

        正确格式示例：
            [0, 2]

        没有相关 Memory：
            []
        """

        ...


class MemorySelectorUnavailableError(RuntimeError):
    """模型选择服务暂时不可用，可以降级到关键词选择。"""


MemorySelectionStrategy = Literal[
    "model",
    "keyword",
    "none",
]


@dataclass(
    frozen=True,
    slots=True,
)
class MemorySelectionResult:
    """一次 Memory Selection 的结构化结果。"""

    entries: tuple[MemoryIndexEntry, ...]
    strategy: MemorySelectionStrategy

    # 只有发生降级时才包含原因。
    fallback_reason: str | None = None


def validate_selection_limit(
    limit: int,
) -> int:
    """校验 Memory Selection 的数量限制。"""

    # bool 是 int 的子类，必须显式排除。
    if type(limit) is not int:
        raise TypeError("Memory Selection limit 必须是整数")

    if not 1 <= limit <= MAX_SELECTED_MEMORIES:
        raise ValueError(
            "Memory Selection limit 必须位于 "
            f"1 到 {MAX_SELECTED_MEMORIES} 之间"
        )

    return limit


def parse_model_selected_indices(
    response_text: str,
    *,
    catalog_size: int,
    limit: int,
) -> tuple[int, ...]:
    """
    解析模型返回的 Catalog 下标。

    只接受纯 JSON 数组：
        [0, 2]

    不接受 Markdown 代码块或解释文字。
    非法输出由上层降级到关键词选择。
    """

    if not isinstance(response_text, str):
        raise TypeError("模型选择结果必须是字符串")

    if type(catalog_size) is not int:
        raise TypeError("catalog_size 必须是整数")

    if catalog_size < 0:
        raise ValueError("catalog_size 不能为负数")

    validated_limit = validate_selection_limit(limit)

    normalized_response = response_text.strip()

    if not normalized_response:
        raise ValueError("模型选择结果不能为空")

    try:
        decoded_value = json.loads(normalized_response)
    except json.JSONDecodeError as error:
        raise ValueError("模型选择结果不是合法 JSON") from error

    if not isinstance(decoded_value, list):
        raise TypeError("模型选择结果必须是 JSON 数组")

    if len(decoded_value) > validated_limit:
        raise ValueError(
            "模型选择结果超过允许的最大 Memory 数量"
        )

    selected_indices: list[int] = []
    seen_indices: set[int] = set()

    for value in decoded_value:
        # 同样防止 true 被当成 1。
        if type(value) is not int:
            raise TypeError("模型选择下标必须是整数")

        if not 0 <= value < catalog_size:
            raise ValueError(
                f"模型选择下标越界：{value}"
            )

        if value in seen_indices:
            raise ValueError(
                f"模型选择包含重复下标：{value}"
            )

        seen_indices.add(value)
        selected_indices.append(value)

    return tuple(selected_indices)


def select_relevant_memory_entries(
    entries: Iterable[MemoryIndexEntry],
    *,
    query: str,
    model_selector: MemoryModelSelector | None = None,
    limit: int = MAX_SELECTED_MEMORIES,
) -> MemorySelectionResult:
    """
    优先使用模型进行 Memory Selection。

    模型不可用或输出不合法时，
    降级到确定性的关键词选择。
    """

    validated_limit = validate_selection_limit(limit)

    catalog = tuple(entries)

    for entry in catalog:
        if not isinstance(entry, MemoryIndexEntry):
            raise TypeError(
                "entries 中的元素必须是 MemoryIndexEntry"
            )

    if not catalog:
        return MemorySelectionResult(
            entries=(),
            strategy="none",
        )

    fallback_reason: str | None = None

    if model_selector is not None:
        try:
            response_text = model_selector(
                query=query,
                catalog=catalog,
                limit=validated_limit,
            )

            selected_indices = parse_model_selected_indices(
                response_text,
                catalog_size=len(catalog),
                limit=validated_limit,
            )

            selected_entries = tuple(
                catalog[index]
                for index in selected_indices
            )

            return MemorySelectionResult(
                entries=selected_entries,
                strategy="model",
            )

        except (
            MemorySelectorUnavailableError,
            TypeError,
            ValueError,
        ) as error:
            # 这里只捕获“预期内可降级”的错误。
            #
            # 不捕获所有 Exception，
            # 避免把代码缺陷伪装成供应商临时失败。
            fallback_reason = (
                f"{type(error).__name__}: {error}"
            )

    keyword_matches = select_memories_by_keywords(
        catalog,
        query=query,
        limit=validated_limit,
    )

    keyword_entries = tuple(
        match.entry
        for match in keyword_matches
    )

    if not keyword_entries:
        return MemorySelectionResult(
            entries=(),
            strategy="none",
            fallback_reason=fallback_reason,
        )

    return MemorySelectionResult(
        entries=keyword_entries,
        strategy="keyword",
        fallback_reason=fallback_reason,
    )