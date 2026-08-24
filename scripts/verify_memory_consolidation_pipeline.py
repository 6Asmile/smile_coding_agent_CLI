"""离线验证 Memory Consolidation Pipeline 的状态与失败边界。"""

import json
import sys
import tempfile
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.memory.consolidation import (
    MemoryConsolidatorUnavailableError,
)
from coding_agent.memory.consolidation_pipeline import (
    consolidate_memories_if_needed,
)
from coding_agent.memory.file_store import FileMemoryStore
from coding_agent.memory.models import MemoryRecord


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def make_record(index: int) -> MemoryRecord:
    """构造具有唯一内容和确定 UUID 的记录。"""

    return MemoryRecord(
        record_id=str(uuid5(NAMESPACE_URL, f"memory-{index}")),
        name=f"memory-{index}",
        description=f"第 {index} 条项目记忆",
        memory_type="project",
        body=f"这是第 {index} 条互不重复的项目事实。",
    )


def prepare_store(
    root: Path,
    *,
    count: int,
    store_type: type[FileMemoryStore] = FileMemoryStore,
) -> FileMemoryStore:
    """在临时目录创建指定数量的 Memory。"""

    store = store_type(root)

    for index in range(count):
        store.create(make_record(index))

    store.rebuild_index()
    return store


def unchanged_payload(records: tuple[MemoryRecord, ...]) -> str:
    """生成每条来源原样保留的合法 JSON。"""

    return json.dumps(
        [
            {
                "source_record_ids": [record.record_id],
                "name": record.name,
                "description": record.description,
                "type": record.memory_type,
                "body": record.body,
            }
            for record in records
        ],
        ensure_ascii=False,
    )


class Consolidator(Protocol):
    """测试替身共享的最小协议。"""

    calls: int

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str: ...


class UnchangedConsolidator:
    """返回合法但无需修改的计划。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str:
        self.calls += 1
        return unchanged_payload(records)


class MergeConsolidator:
    """把前两条记录合并，其余原样保留。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str:
        self.calls += 1
        first, second, *remaining = records
        payload = [
            {
                "source_record_ids": [
                    first.record_id,
                    second.record_id,
                ],
                "name": "merged-project-memory",
                "description": "两条相关项目事实的合并结果",
                "type": "project",
                "body": (
                    f"{first.body}\n{second.body}"
                ),
            },
            *[
                {
                    "source_record_ids": [record.record_id],
                    "name": record.name,
                    "description": record.description,
                    "type": record.memory_type,
                    "body": record.body,
                }
                for record in remaining
            ],
        ]
        return json.dumps(payload, ensure_ascii=False)


class InvalidConsolidator:
    """模拟模型输出协议漂移。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str:
        self.calls += 1
        return "模型解释：我认为这些记忆不需要整理。"


class UnavailableConsolidator:
    """模拟供应商暂时不可用。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str:
        self.calls += 1
        raise MemoryConsolidatorUnavailableError("测试供应商不可用")


class UnknownFailureConsolidator:
    """模拟未知程序缺陷。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str:
        self.calls += 1
        raise RuntimeError("未知 Consolidator 缺陷")


class ConcurrentCreateConsolidator:
    """在模型计算期间模拟其他操作创建 Memory。"""

    def __init__(self, store: FileMemoryStore) -> None:
        self.store = store
        self.calls = 0

    def __call__(self, *, records: tuple[MemoryRecord, ...]) -> str:
        self.calls += 1
        self.store.create(make_record(100))
        self.store.rebuild_index()
        return unchanged_payload(records)


class FailingReplacementStore(FileMemoryStore):
    """模拟持久化阶段磁盘错误。"""

    def replace_all_with_rollback(
        self,
        records: tuple[MemoryRecord, ...],
        *,
        revision_snapshot: dict[str, int],
    ) -> tuple[MemoryRecord, ...]:
        raise OSError("测试磁盘写入失败")


def verify_below_threshold(root: Path) -> None:
    store = prepare_store(root, count=9)
    consolidator = UnchangedConsolidator()
    result = consolidate_memories_if_needed(
        store,
        consolidator=consolidator,
    )
    check(
        result.status == "skipped_below_threshold",
        "低于十条记录时跳过 Consolidation",
    )
    check(
        consolidator.calls == 0,
        "低于阈值时不会调用模型",
    )


def verify_no_changes(root: Path) -> None:
    store = prepare_store(root, count=10)
    before = tuple(store.list_records())
    consolidator = UnchangedConsolidator()
    result = consolidate_memories_if_needed(
        store,
        consolidator=consolidator,
    )
    check(
        result.status == "completed_no_changes",
        "合法无变化计划不会重写 Store",
    )
    check(
        tuple(store.list_records()) == before,
        "无变化计划保持全部记录和 revision 不变",
    )


def verify_merge(root: Path) -> None:
    store = prepare_store(root, count=10)
    result = consolidate_memories_if_needed(
        store,
        consolidator=MergeConsolidator(),
    )
    check(
        result.status == "completed",
        "合法合并计划成功提交",
    )
    check(
        result.input_record_count == 10
        and result.output_record_count == 9,
        "合并前后记录数量统计正确",
    )
    check(
        result.merged_record_count == 1
        and result.updated_record_count == 1,
        "合并与修订数量统计正确",
    )
    check(
        len(store.read_index()) == 9,
        "成功合并后索引包含九条记录",
    )


def verify_safe_skips(root: Path) -> None:
    invalid_store = prepare_store(root / "invalid", count=10)
    invalid_before = tuple(invalid_store.list_records())
    invalid_result = consolidate_memories_if_needed(
        invalid_store,
        consolidator=InvalidConsolidator(),
    )
    check(
        invalid_result.status == "skipped_invalid_output",
        "模型输出不符合协议时安全跳过",
    )
    check(
        tuple(invalid_store.list_records()) == invalid_before,
        "非法模型输出不会修改 Store",
    )

    unavailable_store = prepare_store(root / "unavailable", count=10)
    unavailable_result = consolidate_memories_if_needed(
        unavailable_store,
        consolidator=UnavailableConsolidator(),
    )
    check(
        unavailable_result.status
        == "skipped_consolidator_unavailable",
        "供应商不可用时安全降级",
    )

    conflict_store = prepare_store(root / "conflict", count=10)
    conflict_result = consolidate_memories_if_needed(
        conflict_store,
        consolidator=ConcurrentCreateConsolidator(conflict_store),
    )
    check(
        conflict_result.status == "skipped_snapshot_conflict",
        "模型计算期间 Store 变化时拒绝陈旧计划",
    )
    check(
        len(conflict_result.persisted_records) == 11,
        "快照冲突结果暴露 Store 最新状态",
    )


def verify_hard_failures(root: Path) -> None:
    unknown_store = prepare_store(root / "unknown", count=10)
    try:
        consolidate_memories_if_needed(
            unknown_store,
            consolidator=UnknownFailureConsolidator(),
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("未知 Consolidator 缺陷不能被安全跳过")
    print("[PASS] 未知 Consolidator 缺陷继续向上抛出")

    disk_store = prepare_store(
        root / "disk",
        count=10,
        store_type=FailingReplacementStore,
    )
    try:
        consolidate_memories_if_needed(
            disk_store,
            consolidator=MergeConsolidator(),
        )
    except OSError:
        pass
    else:
        raise AssertionError("磁盘错误不能伪装成模型降级")
    print("[PASS] 持久化磁盘错误继续向上抛出")


def main() -> None:
    """在隔离临时目录中执行全部 Pipeline 验证。"""

    with tempfile.TemporaryDirectory(
        prefix="coding-agent-consolidation-pipeline-"
    ) as temp_directory:
        root = Path(temp_directory)
        verify_below_threshold(root / "below")
        verify_no_changes(root / "no-changes")
        verify_merge(root / "merge")
        verify_safe_skips(root / "safe-skips")
        verify_hard_failures(root / "hard-failures")

    print("\nMemory Consolidation Pipeline 离线验证通过")
    print("本次验证未调用 LLM，也未修改真实 .memory")


if __name__ == "__main__":
    main()
