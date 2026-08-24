"""编排 Memory Extraction、校验、准入与持久化流程。"""

from dataclasses import dataclass
from typing import Any, Literal

from coding_agent.memory.admission import (
    MemoryPersistenceResult,
    persist_memory_candidates,
)
from coding_agent.memory.extraction import (
    MemoryCandidate,
    MemoryExtractor,
    MemoryExtractorUnavailableError,
    parse_memory_candidates,
)
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.memory.pipeline import (
    read_or_rebuild_memory_index,
)
from coding_agent.memory.transcript import (
    build_memory_extraction_dialogue,
)

MemoryExtractionStatus = Literal[
    "completed",
    "skipped_no_dialogue",
    "skipped_extractor_unavailable",
    "skipped_invalid_output",
]


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryExtractionPipelineResult:
    """一次完整 Memory Extraction Pipeline 的结果。"""

    status: MemoryExtractionStatus

    # 进入 Extractor 的对话快照字符数。
    dialogue_chars: int

    # 通过严格 JSON/领域校验的候选。
    candidates: tuple[MemoryCandidate, ...]

    # 持久化准入与写入结果。
    persistence: MemoryPersistenceResult

    # 调用 Extractor 前是否修复过派生 Index。
    catalog_index_rebuilt: bool

    # 只有可降级失败时才包含原因。
    failure_reason: str | None = None


def empty_memory_persistence_result() -> MemoryPersistenceResult:
    """创建没有候选、没有写入的空持久化结果。"""

    return MemoryPersistenceResult(
        decisions=(),
        stored_records=(),
        index_rebuilt=False,
    )


def extract_and_persist_memories(
    store: FileMemoryStore,
    *,
    messages: list[dict[str, Any]],
    extractor: MemoryExtractor,
) -> MemoryExtractionPipelineResult:
    """
    从本轮对话中提取并持久化可复用 Memory。

    流程：
    1. 构造受预算限制的自然语言对话快照；
    2. 读取或修复 Existing Memory Catalog；
    3. 调用无工具 Extraction 模型；
    4. 严格解析模型返回的 JSON；
    5. 执行 scope、临时信息、敏感信息和重复检查；
    6. 保存通过准入的 MemoryRecord；
    7. 重建派生 Index。

    失败边界：
    - 没有有效对话：跳过；
    - 供应商暂时不可用：跳过；
    - 模型输出不符合契约：跳过；
    - 文件损坏、磁盘错误、程序缺陷：继续向上抛出。
    """

    if not isinstance(store, FileMemoryStore):
        raise TypeError("store 必须是 FileMemoryStore")

    if not callable(extractor):
        raise TypeError("extractor 必须可以调用")

    dialogue = build_memory_extraction_dialogue(messages)

    if not dialogue:
        return MemoryExtractionPipelineResult(
            status="skipped_no_dialogue",
            dialogue_chars=0,
            candidates=(),
            persistence=(empty_memory_persistence_result()),
            catalog_index_rebuilt=False,
        )

    existing_catalog, catalog_index_rebuilt = read_or_rebuild_memory_index(store)

    try:
        response_text = extractor(
            dialogue=dialogue,
            existing_catalog=existing_catalog,
        )
    except MemoryExtractorUnavailableError as error:
        return MemoryExtractionPipelineResult(
            status="skipped_extractor_unavailable",
            dialogue_chars=len(dialogue),
            candidates=(),
            persistence=(empty_memory_persistence_result()),
            catalog_index_rebuilt=(catalog_index_rebuilt),
            failure_reason=(f"{type(error).__name__}: {error}"),
        )

    try:
        candidates = parse_memory_candidates(response_text)
    except (
        TypeError,
        ValueError,
    ) as error:
        # 这里捕获的是模型输出不符合协议，
        # 不是 Harness 内部的未知程序异常。
        return MemoryExtractionPipelineResult(
            status="skipped_invalid_output",
            dialogue_chars=len(dialogue),
            candidates=(),
            persistence=(empty_memory_persistence_result()),
            catalog_index_rebuilt=(catalog_index_rebuilt),
            failure_reason=(f"{type(error).__name__}: {error}"),
        )

    persistence_result = persist_memory_candidates(
        store,
        candidates,
    )

    return MemoryExtractionPipelineResult(
        status="completed",
        dialogue_chars=len(dialogue),
        candidates=candidates,
        persistence=persistence_result,
        catalog_index_rebuilt=(catalog_index_rebuilt),
    )
