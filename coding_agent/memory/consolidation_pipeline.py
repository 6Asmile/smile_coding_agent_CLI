"""编排 Memory Consolidation 的模型、校验、计算与持久化流程。"""

from dataclasses import dataclass
from typing import Literal

from coding_agent.memory.consolidation import (
    CONSOLIDATION_THRESHOLD,
    ConsolidatedMemoryDraft,
    MemoryConsolidator,
    MemoryConsolidatorUnavailableError,
    build_consolidated_records,
    parse_consolidation_drafts,
    validate_consolidation_coverage,
)
from coding_agent.memory.errors import MemorySnapshotConflictError
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.memory.models import MemoryRecord

MemoryConsolidationStatus = Literal[
    "completed",
    "completed_no_changes",
    "skipped_below_threshold",
    "skipped_consolidator_unavailable",
    "skipped_invalid_output",
    "skipped_snapshot_conflict",
]


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryConsolidationPipelineResult:
    """一次完整 Memory Consolidation 的结构化结果。"""

    status: MemoryConsolidationStatus
    input_record_count: int
    output_record_count: int
    merged_record_count: int
    updated_record_count: int
    drafts: tuple[ConsolidatedMemoryDraft, ...]
    persisted_records: tuple[MemoryRecord, ...]
    failure_reason: str | None = None


def unchanged_consolidation_result(
    *,
    status: MemoryConsolidationStatus,
    records: tuple[MemoryRecord, ...],
    failure_reason: str | None = None,
) -> MemoryConsolidationPipelineResult:
    """构造没有修改 Store 的 Consolidation 结果。"""

    return MemoryConsolidationPipelineResult(
        status=status,
        input_record_count=len(records),
        output_record_count=len(records),
        merged_record_count=0,
        updated_record_count=0,
        drafts=(),
        persisted_records=records,
        failure_reason=failure_reason,
    )


def count_updated_records(
    existing_records: tuple[MemoryRecord, ...],
    final_records: tuple[MemoryRecord, ...],
) -> int:
    """统计最终集合中发生实际修订的 survivor 数量。"""

    existing_by_id = {
        record.record_id: record
        for record in existing_records
    }

    return sum(
        record != existing_by_id[record.record_id]
        for record in final_records
    )


def consolidate_memories_if_needed(
    store: FileMemoryStore,
    *,
    consolidator: MemoryConsolidator,
) -> MemoryConsolidationPipelineResult:
    """
    在记录达到阈值时执行一次安全的 Memory Consolidation。

    可降级边界：
    - 低于数量阈值：不调用模型；
    - 供应商不可用或输入超预算：保留原记录；
    - 模型 JSON、覆盖关系或安全校验失败：保留原记录；
    - 提交前快照发生变化：放弃陈旧结果，等待下次重试。

    不可降级边界：
    - Memory 文件损坏；
    - 磁盘读写错误；
    - 替换失败且回滚失败；
    - 未知程序异常。
    """

    if not isinstance(store, FileMemoryStore):
        raise TypeError("store 必须是 FileMemoryStore")

    if not callable(consolidator):
        raise TypeError("consolidator 必须可以调用")

    existing_records = tuple(store.list_records())

    if len(existing_records) < CONSOLIDATION_THRESHOLD:
        return unchanged_consolidation_result(
            status="skipped_below_threshold",
            records=existing_records,
        )

    revision_snapshot = {
        record.record_id: record.revision
        for record in existing_records
    }

    try:
        response_text = consolidator(records=existing_records)
    except MemoryConsolidatorUnavailableError as error:
        return unchanged_consolidation_result(
            status="skipped_consolidator_unavailable",
            records=existing_records,
            failure_reason=f"{type(error).__name__}: {error}",
        )

    try:
        drafts = parse_consolidation_drafts(response_text)
        validate_consolidation_coverage(
            drafts,
            existing_records,
        )
        final_records = build_consolidated_records(
            drafts,
            existing_records,
        )
    except (TypeError, ValueError) as error:
        # 这些错误只覆盖模型输出进入领域结构时的协议失败。
        # 文件错误和未知程序异常不在这里捕获。
        return unchanged_consolidation_result(
            status="skipped_invalid_output",
            records=existing_records,
            failure_reason=f"{type(error).__name__}: {error}",
        )

    merged_record_count = len(existing_records) - len(final_records)
    updated_record_count = count_updated_records(
        existing_records,
        final_records,
    )

    if final_records == existing_records:
        # 即使模型认为无需修改，也要确认模型调用期间
        # Store 没有发生创建、更新或删除。
        #
        # 这里不提交任何写操作，因此只需重新读取并报告冲突；
        # 不会覆盖并发写入。
        latest_records = tuple(store.list_records())
        latest_revision_snapshot = {
            record.record_id: record.revision
            for record in latest_records
        }

        if latest_revision_snapshot != revision_snapshot:
            return unchanged_consolidation_result(
                status="skipped_snapshot_conflict",
                records=latest_records,
                failure_reason=(
                    "MemorySnapshotConflictError: "
                    "Memory Store 已在 Consolidation 计算后发生变化"
                ),
            )

        return MemoryConsolidationPipelineResult(
            status="completed_no_changes",
            input_record_count=len(existing_records),
            output_record_count=len(final_records),
            merged_record_count=0,
            updated_record_count=0,
            drafts=drafts,
            persisted_records=existing_records,
        )

    try:
        persisted_records = store.replace_all_with_rollback(
            final_records,
            revision_snapshot=revision_snapshot,
        )
    except MemorySnapshotConflictError as error:
        return unchanged_consolidation_result(
            status="skipped_snapshot_conflict",
            # 冲突表示 Store 已变化，必须返回最新状态，
            # 不能把旧快照继续暴露成当前状态。
            records=tuple(store.list_records()),
            failure_reason=f"{type(error).__name__}: {error}",
        )

    return MemoryConsolidationPipelineResult(
        status="completed",
        input_record_count=len(existing_records),
        output_record_count=len(persisted_records),
        merged_record_count=merged_record_count,
        updated_record_count=updated_record_count,
        drafts=drafts,
        persisted_records=persisted_records,
    )
