"""定义 Memory 持久化层的领域异常。"""


class MemoryStoreError(RuntimeError):
    """Memory 持久化层异常的基类。"""


class MemoryAlreadyExistsError(MemoryStoreError):
    """创建的 Memory record_id 已经存在。"""


class MemoryStoreCorruptionError(MemoryStoreError):
    """Memory 目录或文件出现了不一致状态。"""


class MemoryNotFoundError(MemoryStoreError):
    """要求修改或删除的 Memory 不存在。"""

class MemoryIndexStaleError(MemoryStoreError):
    """Memory Index 与正文主数据不一致，需要重新构建索引。"""

class MemorySnapshotConflictError(MemoryStoreError):
    """
    整批替换前发现 Memory Store 已经发生变化。

    Consolidation 根据旧快照计算结果时，
    其他操作可能已经创建、更新或删除 Memory。
    此时必须放弃本次替换，重新读取后再计算。
    """

class MemoryRevisionConflictError(MemoryStoreError):
    """调用方看到的 revision 已经过期。"""

    def __init__(
        self,
        *,
        record_id: str,
        expected_revision: int,
        current_revision: int,
    ) -> None:
        self.record_id = record_id
        self.expected_revision = expected_revision
        self.current_revision = current_revision

        super().__init__(
            "Memory revision 冲突："
            f"record_id={record_id}, "
            f"expected={expected_revision}, "
            f"current={current_revision}"
        )
