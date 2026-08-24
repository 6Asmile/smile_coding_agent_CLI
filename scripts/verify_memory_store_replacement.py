"""离线验证 Memory Store 的事务式整批替换与异常回滚。"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.memory.errors import MemorySnapshotConflictError
from coding_agent.memory.file_store import FileMemoryStore, next_updated_at
from coding_agent.memory.models import MemoryRecord


def check(condition: bool, message: str) -> None:
    """输出统一断言。"""

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def directory_snapshot(root: Path) -> dict[str, str]:
    """读取测试目录全部文件，供替换前后比较。"""

    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def build_records() -> tuple[MemoryRecord, MemoryRecord]:
    """构造两条可以被合并的测试记录。"""

    first = MemoryRecord(
        record_id="11111111-1111-4111-8111-111111111111",
        name="pytest-command",
        description="项目测试命令",
        memory_type="project",
        body="项目使用 pytest。",
    )
    second = MemoryRecord(
        record_id="22222222-2222-4222-8222-222222222222",
        name="pytest-convention",
        description="项目测试约定",
        memory_type="project",
        body="修改 Python 代码后运行目标 pytest。",
    )

    return first, second


def prepare_store(
    root: Path,
    *,
    store_type: type[FileMemoryStore] = FileMemoryStore,
) -> tuple[FileMemoryStore, tuple[MemoryRecord, MemoryRecord]]:
    """创建具有正文和索引的独立测试 Store。"""

    store = store_type(root)
    records = build_records()

    for record in records:
        store.create(record)

    store.rebuild_index()

    return store, records


def revision_snapshot(
    records: tuple[MemoryRecord, ...],
) -> dict[str, int]:
    """构建调用方读取时看到的 revision 快照。"""

    return {
        record.record_id: record.revision
        for record in records
    }


def merged_survivor(record: MemoryRecord) -> MemoryRecord:
    """构造合法的合并后 survivor。"""

    return replace(
        record,
        description="项目使用 pytest 的测试约定",
        body="项目使用 pytest；修改 Python 代码后先运行目标测试。",
        revision=record.revision + 1,
        updated_at=next_updated_at(record),
    )


class FailOnceAtomicWriteStore(FileMemoryStore):
    """在指定写入次数只失败一次，用于验证回滚。"""

    def __init__(self, root: str | Path) -> None:
        super().__init__(root)
        self.fail_on_write_number: int | None = None
        self.write_count = 0

    def arm_failure(self, write_number: int) -> None:
        """从下一次写入开始计数并启用一次故障。"""

        self.write_count = 0
        self.fail_on_write_number = write_number

    def _atomic_write(self, target_path: Path, content: str) -> None:
        self.write_count += 1

        if self.write_count == self.fail_on_write_number:
            # 先解除故障，使后续恢复写入能够成功。
            self.fail_on_write_number = None
            raise OSError("注入的一次性文件写入故障")

        super()._atomic_write(target_path, content)


class FailOnceIndexStore(FileMemoryStore):
    """只让下一次索引重建失败。"""

    def __init__(self, root: str | Path) -> None:
        super().__init__(root)
        self.fail_next_rebuild = False

    def rebuild_index(self) -> Path:
        if self.fail_next_rebuild:
            self.fail_next_rebuild = False
            raise OSError("注入的一次性索引重建故障")

        return super().rebuild_index()


def verify_successful_replacement(root: Path) -> None:
    """验证正常替换、合并删除和索引一致性。"""

    store, source_records = prepare_store(root)
    first, second = source_records
    final_record = merged_survivor(second)

    persisted = store.replace_all_with_rollback(
        (final_record,),
        revision_snapshot=revision_snapshot(source_records),
    )

    check(
        len(persisted) == 1,
        "正常整批替换只保留一条 survivor",
    )
    check(
        persisted[0].record_id == second.record_id,
        "整批替换保留预期 survivor UUID",
    )
    check(
        store.get(first.record_id) is None,
        "被合并记录已经从 Store 删除",
    )

    index_entries = store.read_index()
    check(
        len(index_entries) == 1
        and index_entries[0].record_id == second.record_id,
        "替换后索引与正文主数据一致",
    )


def verify_snapshot_conflicts(root: Path) -> None:
    """验证更新和新增记录都会阻止陈旧计划提交。"""

    store, source_records = prepare_store(root)
    _, second = source_records
    stale_snapshot = revision_snapshot(source_records)
    final_record = merged_survivor(second)

    store.update(
        second.record_id,
        expected_revision=second.revision,
        body="其他操作已经更新了这条 Memory。",
    )
    before_attempt = directory_snapshot(root)

    try:
        store.replace_all_with_rollback(
            (final_record,),
            revision_snapshot=stale_snapshot,
        )
    except MemorySnapshotConflictError:
        pass
    else:
        raise AssertionError("revision 变化时必须拒绝陈旧计划")

    check(
        directory_snapshot(root) == before_attempt,
        "revision 快照冲突时磁盘完全不变",
    )

    current_records = tuple(store.list_records())
    snapshot_before_create = revision_snapshot(current_records)
    added = MemoryRecord(
        record_id="33333333-3333-4333-8333-333333333333",
        name="new-record",
        description="并发创建的新记录",
        memory_type="project",
        body="这条记录不能被旧计划静默删除。",
    )
    store.create(added)
    store.rebuild_index()
    before_create_conflict = directory_snapshot(root)

    try:
        store.replace_all_with_rollback(
            current_records,
            revision_snapshot=snapshot_before_create,
        )
    except MemorySnapshotConflictError:
        pass
    else:
        raise AssertionError("记录集合变化时必须拒绝陈旧计划")

    check(
        directory_snapshot(root) == before_create_conflict,
        "新增记录导致快照冲突且不会被旧计划删除",
    )


def verify_preflight_rejections(root: Path) -> None:
    """验证非法最终状态在删除文件前被拒绝。"""

    store, source_records = prepare_store(root)
    _, second = source_records
    snapshot = revision_snapshot(source_records)
    before_attempt = directory_snapshot(root)

    changed_without_revision = replace(
        second,
        body="内容变化但 revision 没有增加。",
        updated_at=next_updated_at(second),
    )

    try:
        store.replace_all_with_rollback(
            (changed_without_revision,),
            revision_snapshot=snapshot,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("内容变化但 revision 未增加时必须拒绝")

    check(
        directory_snapshot(root) == before_attempt,
        "非法 revision 在修改磁盘前被拒绝",
    )

    invented_record = MemoryRecord(
        record_id="44444444-4444-4444-8444-444444444444",
        name="invented-record",
        description="伪造的新永久身份",
        memory_type="project",
        body="Consolidation 不能创造新 UUID。",
    )

    try:
        store.replace_all_with_rollback(
            (invented_record,),
            revision_snapshot=snapshot,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("快照外的新 UUID 必须被拒绝")

    check(
        directory_snapshot(root) == before_attempt,
        "伪造新 record_id 在修改磁盘前被拒绝",
    )


def verify_write_failure_rollback(root: Path) -> None:
    """验证正文写入失败时恢复旧正文和旧索引。"""

    raw_store, source_records = prepare_store(
        root,
        store_type=FailOnceAtomicWriteStore,
    )
    store = raw_store
    check(
        isinstance(store, FailOnceAtomicWriteStore),
        "写入故障测试 Store 创建成功",
    )
    before_attempt = directory_snapshot(root)
    final_record = merged_survivor(source_records[1])

    store.arm_failure(1)

    try:
        store.replace_all_with_rollback(
            (final_record,),
            revision_snapshot=revision_snapshot(source_records),
        )
    except OSError:
        pass
    else:
        raise AssertionError("注入的正文写入故障必须向上抛出")

    check(
        directory_snapshot(root) == before_attempt,
        "正文写入失败后旧正文和旧索引完整恢复",
    )
    check(
        not tuple(root.rglob("*.tmp")),
        "正文写入失败后没有残留临时文件",
    )


def verify_index_failure_rollback(root: Path) -> None:
    """验证索引重建失败时恢复全部旧状态。"""

    raw_store, source_records = prepare_store(
        root,
        store_type=FailOnceIndexStore,
    )
    store = raw_store
    check(
        isinstance(store, FailOnceIndexStore),
        "索引故障测试 Store 创建成功",
    )
    before_attempt = directory_snapshot(root)
    final_record = merged_survivor(source_records[1])

    store.fail_next_rebuild = True

    try:
        store.replace_all_with_rollback(
            (final_record,),
            revision_snapshot=revision_snapshot(source_records),
        )
    except OSError:
        pass
    else:
        raise AssertionError("注入的索引重建故障必须向上抛出")

    check(
        directory_snapshot(root) == before_attempt,
        "索引重建失败后旧正文和旧索引完整恢复",
    )
    check(
        not tuple(root.rglob("*.tmp")),
        "索引失败回滚后没有残留临时文件",
    )


def main() -> None:
    """在完全隔离的临时目录执行全部验证。"""

    with tempfile.TemporaryDirectory(
        prefix="coding-agent-memory-replace-"
    ) as temp_directory:
        base = Path(temp_directory)

        verify_successful_replacement(base / "success")
        verify_snapshot_conflicts(base / "conflicts")
        verify_preflight_rejections(base / "preflight")
        verify_write_failure_rollback(base / "write-failure")
        verify_index_failure_rollback(base / "index-failure")

    print("\nMemory Store 事务式整批替换离线验证通过")
    print("全部验证使用临时目录，未修改项目真实 .memory")


if __name__ == "__main__":
    main()
