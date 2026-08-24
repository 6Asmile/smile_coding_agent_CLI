"""组合 Memory Index、Selection 与正文加载流程。"""

from dataclasses import dataclass

from coding_agent.memory.errors import MemoryIndexStaleError
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.memory.index import (
    MEMORY_INDEX_FILENAME,
    MemoryIndexEntry,
)
from coding_agent.memory.loader import (
    MAX_RECALLED_MEMORY_BODY_CHARS,
    MAX_RECALLED_MEMORY_CONTEXT_CHARS,
    MemoryRecallResult,
    load_recalled_memories,
)
from coding_agent.memory.recall import MAX_SELECTED_MEMORIES
from coding_agent.memory.selection import (
    MemoryModelSelector,
    MemorySelectionResult,
    select_relevant_memory_entries,
)

# Stale 恢复最多执行一次。
#
# 防止底层数据持续变化时进入无限重建循环。
MAX_MEMORY_INDEX_RECOVERY_ATTEMPTS = 1


@dataclass(
    frozen=True,
    slots=True,
)
class MemoryPipelineResult:
    """一次完整 Memory Recall Pipeline 的结果。"""

    selection: MemorySelectionResult
    recall: MemoryRecallResult

    # 当前调用过程中是否重建过 Index。
    index_rebuilt: bool

    # 因 stale 而进行的恢复次数。
    recovery_attempts: int


def count_memory_record_files(
    store: FileMemoryStore,
) -> int:
    """
    统计 Memory 正文文件数量。

    这里只读取目录项，不读取正文内容。
    MEMORY.md 是派生索引，不属于正文记录。
    """

    if not isinstance(store, FileMemoryStore):
        raise TypeError("store 必须是 FileMemoryStore")

    return sum(1 for path in store.root.glob("*.md") if path.name != MEMORY_INDEX_FILENAME)


def read_or_rebuild_memory_index(
    store: FileMemoryStore,
) -> tuple[
    tuple[MemoryIndexEntry, ...],
    bool,
]:
    """
    读取 Memory Index；缺失、损坏或数量不一致时重建。

    返回：
        Index 条目；
        本次是否发生重建。
    """

    if not isinstance(store, FileMemoryStore):
        raise TypeError("store 必须是 FileMemoryStore")

    index_path = store.root / MEMORY_INDEX_FILENAME

    index_rebuilt = False

    if not index_path.exists():
        store.rebuild_index()
        index_rebuilt = True

    try:
        entries = tuple(store.read_index())
    except (
        TypeError,
        ValueError,
    ):
        # Index 是派生数据。
        #
        # 解析失败时从正文主数据重建，
        # 不使用损坏的 Index 继续运行。
        store.rebuild_index()
        index_rebuilt = True
        entries = tuple(store.read_index())

    record_file_count = count_memory_record_files(store)

    if len(entries) != record_file_count:
        # 常见原因：
        # 1. 写入正文后进程在更新 Index 前退出；
        # 2. 手动删除或新增了正文文件；
        # 3. 旧版本程序没有维护 Index。
        store.rebuild_index()
        index_rebuilt = True
        entries = tuple(store.read_index())

    return entries, index_rebuilt


def recall_memory_context(
    store: FileMemoryStore,
    *,
    query: str,
    model_selector: MemoryModelSelector | None = None,
    selection_limit: int = MAX_SELECTED_MEMORIES,
    max_body_chars: int = MAX_RECALLED_MEMORY_BODY_CHARS,
    max_context_chars: int = MAX_RECALLED_MEMORY_CONTEXT_CHARS,
) -> MemoryPipelineResult:
    """
    执行完整的 Memory Recall Pipeline。

    流程：
    1. 读取或修复 Index；
    2. 模型选择或关键词降级；
    3. 加载正文并执行预算；
    4. Index stale 时最多重建并重试一次。
    """

    if not isinstance(store, FileMemoryStore):
        raise TypeError("store 必须是 FileMemoryStore")

    index_rebuilt = False
    recovery_attempts = 0

    # 第一次正常执行，加上最多一次 stale 恢复。
    total_attempts = 1 + MAX_MEMORY_INDEX_RECOVERY_ATTEMPTS

    for attempt_number in range(total_attempts):
        entries, rebuilt_now = read_or_rebuild_memory_index(store)

        if rebuilt_now:
            index_rebuilt = True

        selection_result = select_relevant_memory_entries(
            entries,
            query=query,
            model_selector=model_selector,
            limit=selection_limit,
        )

        try:
            recall_result = load_recalled_memories(
                store,
                selection_result.entries,
                max_body_chars=max_body_chars,
                max_context_chars=max_context_chars,
            )
        except MemoryIndexStaleError:
            is_last_attempt = attempt_number == total_attempts - 1

            if is_last_attempt:
                # 已经恢复过一次仍然 stale，
                # 说明数据可能持续变化，不能无限重试。
                raise

            store.rebuild_index()

            index_rebuilt = True
            recovery_attempts += 1

            # 必须重新进行 Selection。
            #
            # Index 重建后条目顺序、description 和 revision
            # 都可能发生变化，不能沿用旧选择结果。
            continue

        return MemoryPipelineResult(
            selection=selection_result,
            recall=recall_result,
            index_rebuilt=index_rebuilt,
            recovery_attempts=recovery_attempts,
        )

    # 正常控制流不应到达这里。
    raise RuntimeError("Memory Recall Pipeline 未产生结果")
