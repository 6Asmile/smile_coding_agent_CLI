"""提供基于本地 Markdown 文件的 Memory Store。"""

import os
import tempfile
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from threading import RLock
from uuid import UUID

from coding_agent.memory.errors import (
    MemoryAlreadyExistsError,
    MemoryNotFoundError,
    MemoryRevisionConflictError,
    MemorySnapshotConflictError,
    MemoryStoreCorruptionError,
)
from coding_agent.memory.index import (
    MEMORY_INDEX_FILENAME,
    MemoryIndexEntry,
    build_memory_index_entry,
    parse_memory_index,
    render_memory_index,
)
from coding_agent.memory.models import (
    MemoryRecord,
    MemoryType,
    utc_now,
)
from coding_agent.memory.storage import (
    memory_slug,
    parse_memory_document,
    render_memory_document,
)


def normalize_record_id(
    record_id: str,
) -> str:
    """
    校验并规范化外部传入的 Memory record_id。

    只有合法 UUID 才能参与文件路径构造，
    从源头阻止路径穿越和非法 glob 模式。
    """

    if not isinstance(record_id, str):
        raise TypeError("record_id 必须是字符串")

    normalized_value = record_id.strip()

    if not normalized_value:
        raise ValueError("record_id 不能为空")

    try:
        return str(UUID(normalized_value))
    except ValueError as error:
        raise ValueError("record_id 必须是合法 UUID") from error


def validate_expected_revision(
    expected_revision: int,
) -> int:
    """
    校验调用方提供的乐观并发版本。

    bool 是 int 的子类，因此必须使用 type(...) is int。
    """

    if type(expected_revision) is not int:
        raise TypeError("expected_revision 必须是整数")

    if expected_revision < 1:
        raise ValueError("expected_revision 必须大于或等于 1")

    return expected_revision


def next_updated_at(
    current_record: MemoryRecord,
) -> datetime:
    """
    生成严格晚于当前记录的更新时间。

    正常情况下使用真实 UTC 当前时间；
    如果系统时钟回拨或精度不足，则至少增加 1 微秒。
    """

    if not isinstance(
        current_record,
        MemoryRecord,
    ):
        raise TypeError("current_record 必须是 MemoryRecord")

    current_time = utc_now()

    if current_time > current_record.updated_at:
        return current_time

    return current_record.updated_at + timedelta(microseconds=1)

def validate_revision_snapshot(
    revision_snapshot: dict[str, int],
) -> dict[str, int]:
    """
    校验并规范化整批操作使用的 revision 快照。

    快照格式：

        {
            "record-uuid": 3,
            "another-record-uuid": 1,
        }

    dict 的键集合代表调用方在计算 Consolidation 时
    看到的全部 Memory。
    """

    if not isinstance(revision_snapshot, dict):
        raise TypeError("revision_snapshot 必须是 dict")

    normalized_snapshot: dict[str, int] = {}

    for record_id, revision in revision_snapshot.items():
        normalized_record_id = normalize_record_id(record_id)

        validated_revision = validate_expected_revision(revision)

        if normalized_record_id in normalized_snapshot:
            raise ValueError(
                "revision_snapshot 包含重复 record_id："
                f"{normalized_record_id}"
            )

        normalized_snapshot[normalized_record_id] = validated_revision

    return normalized_snapshot

class FileMemoryStore:
    """
    使用 Markdown 文件保存跨会话长期记忆。

    当前版本提供：
    1. create：创建新记忆；
    2. get：按 record_id 获取记忆；
    3. list_records：列出全部记忆。

    当前锁只保护同一个 Python 进程中的并发访问。
    跨进程并发控制会在后续单独讨论。
    """

    def __init__(
        self,
        root: str | Path,
    ) -> None:
        """初始化并创建 Memory 根目录。"""

        if not isinstance(
            root,
            str | Path,
        ):
            raise TypeError("Memory 根目录必须是 str 或 Path")

        root_path = Path(root).expanduser()

        if root_path.exists() and not root_path.is_dir():
            raise NotADirectoryError(f"Memory 根路径不是目录：{root_path}")

        root_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._root = root_path.resolve()

        # RLock 是可重入锁。
        #
        # 当前方法可能在持有锁时调用另一个内部方法，
        # 使用普通 Lock 容易因重复获取同一把锁而死锁。
        self._lock = RLock()

    @property
    def root(self) -> Path:
        """返回规范化后的 Memory 根目录。"""

        return self._root

    def _path_for_record(
        self,
        record: MemoryRecord,
    ) -> Path:
        """根据记录身份和名称生成目标文件路径。"""

        if not isinstance(
            record,
            MemoryRecord,
        ):
            raise TypeError("record 必须是 MemoryRecord")

        readable_slug = memory_slug(record.name)

        filename = f"{record.record_id}--{readable_slug}.md"

        return self._root / filename

    def _find_record_path(
        self,
        record_id: str,
    ) -> Path | None:
        """
        按 record_id 查找 Memory 文件。

        一个 record_id 最多只能对应一个文件。
        如果发现多个文件，说明目录已经不一致。
        """

        normalized_record_id = normalize_record_id(record_id)

        matching_paths = sorted(self._root.glob(f"{normalized_record_id}--*.md"))

        if len(matching_paths) > 1:
            raise MemoryStoreCorruptionError(
                f"同一个 record_id 对应多个文件：{normalized_record_id}"
            )

        if not matching_paths:
            return None

        return matching_paths[0]

    def _atomic_write(
        self,
        target_path: Path,
        content: str,
    ) -> None:
        """
        把文本原子写入目标文件。

        流程：
        1. 在目标目录创建临时文件；
        2. 写入完整内容；
        3. flush 到 Python 缓冲区；
        4. fsync 到操作系统；
        5. 使用 os.replace 原子替换目标文件。
        """

        if not isinstance(
            target_path,
            Path,
        ):
            raise TypeError("target_path 必须是 Path")

        if not isinstance(content, str):
            raise TypeError("content 必须是字符串")

        file_descriptor, temp_name = tempfile.mkstemp(
            prefix=(f".{target_path.name}."),
            suffix=".tmp",
            dir=target_path.parent,
        )

        temp_path = Path(temp_name)

        try:
            with os.fdopen(
                file_descriptor,
                mode="w",
                encoding="utf-8",
                newline="\n",
            ) as temp_file:
                temp_file.write(content)

                # 将 Python 用户态缓冲写入操作系统。
                temp_file.flush()

                # 尽量把文件内容同步到底层存储。
                os.fsync(temp_file.fileno())

            # 临时文件和目标文件处于同一目录，
            # os.replace 可以避免读取到半写入文件。
            os.replace(
                temp_path,
                target_path,
            )
        finally:
            # 如果写入或替换中途失败，
            # 清理可能残留的临时文件。
            temp_path.unlink(missing_ok=True)

    def create(
        self,
        record: MemoryRecord,
    ) -> Path:
        """
        创建一条新 Memory，并返回最终文件路径。

        create 只接受 revision=1 的新记录。
        已存在的 record_id 不允许被静默覆盖。
        """

        if not isinstance(
            record,
            MemoryRecord,
        ):
            raise TypeError("record 必须是 MemoryRecord")

        if record.revision != 1:
            raise ValueError("新创建的 Memory revision 必须为 1")

        with self._lock:
            existing_path = self._find_record_path(record.record_id)

            if existing_path is not None:
                raise MemoryAlreadyExistsError(f"Memory 已经存在：{record.record_id}")

            target_path = self._path_for_record(record)

            document = render_memory_document(record)

            self._atomic_write(
                target_path,
                document,
            )

            return target_path

    def get(
        self,
        record_id: str,
    ) -> MemoryRecord | None:
        """
        按 record_id 获取 Memory。

        不存在时返回 None；
        文件损坏时抛异常，不伪装成不存在。
        """

        normalized_record_id = normalize_record_id(record_id)

        with self._lock:
            record_path = self._find_record_path(normalized_record_id)

            if record_path is None:
                return None

            document = record_path.read_text(encoding="utf-8")

            record = parse_memory_document(document)

            # 文件名身份和文件内容身份必须一致。
            if record.record_id != normalized_record_id:
                raise MemoryStoreCorruptionError(
                    f"Memory 文件名与文档中的 record_id 不一致：{record_path.name}"
                )

            return record

    def update(
        self,
        record_id: str,
        *,
        expected_revision: int,
        name: str | None = None,
        description: str | None = None,
        memory_type: MemoryType | None = None,
        body: str | None = None,
    ) -> MemoryRecord:
        """
        使用乐观并发控制更新一条 Memory。

        只有调用方看到的 expected_revision
        与当前持久化 revision 相等时才允许更新。

        没有发生实际内容变化时返回原记录，
        不增加 revision，也不修改 updated_at。
        """

        normalized_record_id = normalize_record_id(record_id)

        validated_revision = validate_expected_revision(expected_revision)

        if all(
            value is None
            for value in (
                name,
                description,
                memory_type,
                body,
            )
        ):
            raise ValueError("update 至少需要提供一个修改字段")

        with self._lock:
            current_record = self.get(normalized_record_id)

            if current_record is None:
                raise MemoryNotFoundError(f"Memory 不存在：{normalized_record_id}")

            if current_record.revision != validated_revision:
                raise (
                    MemoryRevisionConflictError(
                        record_id=(normalized_record_id),
                        expected_revision=(validated_revision),
                        current_revision=(current_record.revision),
                    )
                )

            # dataclasses.replace 会重新调用
            # MemoryRecord.__post_init__，
            # 因此新输入仍会经过完整领域校验。
            candidate_record = replace(
                current_record,
                name=(current_record.name if name is None else name),
                description=(current_record.description if description is None else description),
                memory_type=(current_record.memory_type if memory_type is None else memory_type),
                body=(current_record.body if body is None else body),
            )

            current_content = (
                current_record.name,
                current_record.description,
                current_record.memory_type,
                current_record.body,
            )

            candidate_content = (
                candidate_record.name,
                candidate_record.description,
                candidate_record.memory_type,
                candidate_record.body,
            )

            # 幂等更新：
            # 规范化后内容没有变化时，
            # 不产生无意义的新 revision。
            if candidate_content == current_content:
                return current_record

            updated_record = replace(
                candidate_record,
                revision=(current_record.revision + 1),
                updated_at=next_updated_at(current_record),
            )

            current_path = self._find_record_path(normalized_record_id)

            # 在持有锁且刚刚成功读取的情况下，
            # 路径理论上不应该消失。
            if current_path is None:
                raise MemoryStoreCorruptionError(
                    f"Memory 在更新过程中意外消失：{normalized_record_id}"
                )

            updated_document = render_memory_document(updated_record)

            # 即使 name 发生变化，也继续覆盖原路径。
            # 文件名中的 slug 只是创建时的人类可读标签。
            self._atomic_write(
                current_path,
                updated_document,
            )

            return updated_record

    def delete(
        self,
        record_id: str,
        *,
        expected_revision: int,
    ) -> MemoryRecord:
        """
        使用 revision 保护删除操作。

        返回被删除的记录，便于上层记录审计日志。
        """

        normalized_record_id = normalize_record_id(record_id)

        validated_revision = validate_expected_revision(expected_revision)

        with self._lock:
            current_record = self.get(normalized_record_id)

            if current_record is None:
                raise MemoryNotFoundError(f"Memory 不存在：{normalized_record_id}")

            if current_record.revision != validated_revision:
                raise (
                    MemoryRevisionConflictError(
                        record_id=(normalized_record_id),
                        expected_revision=(validated_revision),
                        current_revision=(current_record.revision),
                    )
                )

            current_path = self._find_record_path(normalized_record_id)

            if current_path is None:
                raise MemoryStoreCorruptionError(
                    f"Memory 在删除过程中意外消失：{normalized_record_id}"
                )

            current_path.unlink()

            return current_record

    def rebuild_index(
        self,
    ) -> Path:
        """
        根据当前全部 Memory 正文文件重新生成轻量索引。

        正文文件是主数据，索引只是派生数据。
        因此索引丢失或损坏时可以安全重建。
        """

        with self._lock:
            records = self.list_records()

            entries = []

            for record in records:
                record_path = self._find_record_path(record.record_id)

                if record_path is None:
                    raise MemoryStoreCorruptionError(
                        f"重建索引时 Memory 文件意外消失：{record.record_id}"
                    )

                entries.append(
                    build_memory_index_entry(
                        record,
                        filename=record_path.name,
                    )
                )

            index_document = render_memory_index(entries)

            index_path = self._root / MEMORY_INDEX_FILENAME

            # 继续复用已有原子写入能力，
            # 防止其他读取者看到只写了一半的索引。
            self._atomic_write(
                index_path,
                index_document,
            )

            return index_path

    def read_index(
        self,
    ) -> list[MemoryIndexEntry]:
        """
        读取轻量 Memory Index。

        索引不存在时返回空列表；
        索引内容损坏时抛出异常，不能伪装成没有记忆。
        """

        with self._lock:
            index_path = self._root / MEMORY_INDEX_FILENAME

            if not index_path.exists():
                return []

            document = index_path.read_text(encoding="utf-8")

            return parse_memory_index(document)

    def list_records(
        self,
    ) -> list[MemoryRecord]:
        """
        读取全部 Memory。

        当前采用严格策略：
        任意文件损坏都会让整个遍历失败，
        防止 Agent 在不完整索引上继续运行。
        """

        with self._lock:
            records: list[MemoryRecord] = []

            seen_record_ids: set[str] = set()

            for record_path in sorted(self._root.glob("*.md")):
                # MEMORY.md 是轻量索引，不是普通 MemoryRecord。
                if record_path.name == MEMORY_INDEX_FILENAME:
                    continue

                document = record_path.read_text(encoding="utf-8")

                record = parse_memory_document(document)

                expected_prefix = f"{record.record_id}--"

                if not record_path.name.startswith(expected_prefix):
                    raise MemoryStoreCorruptionError(
                        f"Memory 文件名与文档身份不一致：{record_path.name}"
                    )

                if record.record_id in seen_record_ids:
                    raise MemoryStoreCorruptionError(
                        f"Memory 目录包含重复 record_id：{record.record_id}"
                    )

                seen_record_ids.add(record.record_id)

                records.append(record)

            # 最近更新的记忆排在最前面。
            #
            # record_id 作为第二排序键，
            # 保证更新时间相同时仍有稳定顺序。
            records.sort(
                key=lambda item: (
                    item.updated_at,
                    item.record_id,
                ),
                reverse=True,
            )

            return records

    def replace_all_with_rollback(
        self,
        records: tuple[MemoryRecord, ...],
        *,
        revision_snapshot: dict[str, int],
    ) -> tuple[MemoryRecord, ...]:
        """
        使用 revision 快照保护的事务式整批替换。

        流程：

        1. 校验最终记录集合；
        2. 校验当前 Store 与计算时快照完全一致；
        3. 在内存中预渲染全部最终文档；
        4. 保存旧正文文件和旧索引快照；
        5. 删除旧正文并写入最终正文；
        6. 重建索引；
        7. 任一步失败时恢复旧快照。

        注意：
        这是普通异常下的事务式回滚，
        不是跨文件的真正 ACID 原子事务。
        """

        if not isinstance(records, tuple):
            raise TypeError("records 必须是 tuple")

        if any(
            not isinstance(record, MemoryRecord)
            for record in records
        ):
            raise TypeError("records 中存在非法对象")

        normalized_revision_snapshot = validate_revision_snapshot(
            revision_snapshot
        )

        final_record_ids = [
            record.record_id
            for record in records
        ]

        if len(set(final_record_ids)) != len(final_record_ids):
            raise ValueError("最终记录集合包含重复 record_id")

        snapshot_record_ids = set(normalized_revision_snapshot)

        # Consolidation 可以合并并删除重复记录，
        # 但不能在这里凭空创建不存在的新永久身份。
        unknown_final_record_ids = (
            set(final_record_ids)
            - snapshot_record_ids
        )

        if unknown_final_record_ids:
            raise ValueError(
                "最终记录集合包含快照中不存在的 record_id："
                + ", ".join(sorted(unknown_final_record_ids))
            )

        if normalized_revision_snapshot and not records:
            raise ValueError(
                "Consolidation 不能把非空 Memory Store 整体清空"
            )

        with self._lock:
            # 在真正修改磁盘前重新读取当前状态。
            current_records = tuple(self.list_records())

            current_revision_snapshot = {
                record.record_id: record.revision
                for record in current_records
            }

            if (
                current_revision_snapshot
                != normalized_revision_snapshot
            ):
                raise MemorySnapshotConflictError(
                    "Memory Store 已在 Consolidation 计算后发生变化"
                )

            current_by_id = {
                record.record_id: record
                for record in current_records
            }

            # 对最终记录的身份、revision 和创建时间执行额外保护。
            for final_record in records:
                current_record = current_by_id[
                    final_record.record_id
                ]

                if (
                    final_record.created_at
                    != current_record.created_at
                ):
                    raise ValueError(
                        "Consolidation 不能修改 Memory created_at："
                        f"{final_record.record_id}"
                    )

                current_content = (
                    current_record.name,
                    current_record.description,
                    current_record.memory_type,
                    current_record.body,
                )

                final_content = (
                    final_record.name,
                    final_record.description,
                    final_record.memory_type,
                    final_record.body,
                )

                content_changed = (
                    current_content
                    != final_content
                )

                if content_changed:
                    expected_final_revision = (
                        current_record.revision + 1
                    )

                    if (
                        final_record.revision
                        != expected_final_revision
                    ):
                        raise ValueError(
                            "内容变化后的 revision 不正确："
                            f"record_id={final_record.record_id}, "
                            f"expected={expected_final_revision}, "
                            f"actual={final_record.revision}"
                        )
                else:
                    allowed_revisions = {
                        current_record.revision,
                        current_record.revision + 1,
                    }

                    if (
                        final_record.revision
                        not in allowed_revisions
                    ):
                        raise ValueError(
                            "未改变内容的最终 revision 不合法："
                            f"record_id={final_record.record_id}"
                        )

                if (
                    final_record.revision
                    > current_record.revision
                    and final_record.updated_at
                    <= current_record.updated_at
                ):
                    raise ValueError(
                        "新 revision 的 updated_at "
                        "必须晚于当前记录："
                        f"{final_record.record_id}"
                    )

            # 在删除任何文件前预先渲染所有最终文档。
            #
            # 如果某个记录无法序列化，
            # 应该在真实文件仍然完整时直接失败。
            rendered_final_documents: dict[str, str] = {}

            for record in records:
                target_path = self._path_for_record(record)

                if target_path.name in rendered_final_documents:
                    raise ValueError(
                        "最终记录生成了重复文件名："
                        f"{target_path.name}"
                    )

                rendered_final_documents[target_path.name] = (
                    render_memory_document(record)
                )

            index_path = (
                self._root
                / MEMORY_INDEX_FILENAME
            )

            # 快照正文文件。
            record_snapshot = {
                path.name: path.read_text(encoding="utf-8")
                for path in self._root.glob("*.md")
                if path.name != MEMORY_INDEX_FILENAME
            }

            # 索引可能还没有建立，因此需要同时保存“是否存在”。
            index_existed = index_path.exists()

            index_snapshot = (
                index_path.read_text(encoding="utf-8")
                if index_existed
                else None
            )

            try:
                # 删除当前全部正文文件。
                for path in self._root.glob("*.md"):
                    if path.name == MEMORY_INDEX_FILENAME:
                        continue

                    path.unlink()

                # 写入经过完整预验证的最终文档。
                for filename, document in (
                    rendered_final_documents.items()
                ):
                    self._atomic_write(
                        self._root / filename,
                        document,
                    )

                # 正文是主数据，索引是派生数据。
                self.rebuild_index()

                # 写后重新从磁盘读取，确认最终状态能够完整解析，
                # 且持久化身份集合与调用方预期一致。
                #
                # 该验证必须位于 try 中：
                # 验证失败也属于替换失败，需要恢复旧快照。
                persisted_records = tuple(self.list_records())

                persisted_record_ids = {
                    record.record_id
                    for record in persisted_records
                }

                if persisted_record_ids != set(final_record_ids):
                    raise MemoryStoreCorruptionError(
                        "整批替换后的 Memory 集合与预期不一致"
                    )

            except Exception:
                # 替换中任一步失败，都尝试恢复操作前快照。
                #
                # 不在这里吞掉原异常；
                # 恢复完成后使用 bare raise 继续抛出原始错误。
                for path in self._root.glob("*.md"):
                    if path.name == MEMORY_INDEX_FILENAME:
                        continue

                    path.unlink(missing_ok=True)

                for filename, document in record_snapshot.items():
                    self._atomic_write(
                        self._root / filename,
                        document,
                    )

                if index_existed:
                    if index_snapshot is None:
                        raise MemoryStoreCorruptionError(
                            "Memory Index 快照状态不一致"
                        )

                    self._atomic_write(
                        index_path,
                        index_snapshot,
                    )
                else:
                    index_path.unlink(missing_ok=True)

                raise

            return persisted_records
