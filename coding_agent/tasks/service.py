"""任务依赖图和状态机服务。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from coding_agent.tasks.errors import TaskNotFoundError, TaskValidationError
from coding_agent.tasks.file_store import FileTaskStore
from coding_agent.tasks.locking import (
    TaskStoreTransactionLock,
)
from coding_agent.tasks.models import (
    MAX_TASK_DEPENDENCIES,
    TaskRecord,
    TaskStatus,
    validate_owner,
    validate_task_id,
    validate_worktree_name,
)

TaskWorkspaceResolver = Callable[[TaskRecord], Path]


class TaskService:
    """在文件存储之上实现 DAG 依赖与任务生命周期。"""

    def __init__(
        self,
        store: FileTaskStore,
        *,
        workspace_resolver: TaskWorkspaceResolver | None = None,
    ) -> None:
        self.store = store
        self._workspace_resolver = workspace_resolver

        # 所有改变 Task Store 的业务事务
        # 必须复用同一套锁协议。
        self._transaction_lock = TaskStoreTransactionLock(root=store.root)

    def create(
        self,
        *,
        subject: str,
        description: str = "",
    ) -> TaskRecord:
        """创建一条无依赖的 pending 任务。"""

        with self._transaction_lock.acquire():
            return self.store.create(
                subject=subject,
                description=description,
            )

    def get(self, task_id: object) -> TaskRecord:
        """读取单条任务。"""

        return self.store.load(task_id)

    def list_all(self) -> list[TaskRecord]:
        """列出全部任务。"""

        return self.store.list_all()

    def _depends_on(self, start_id: str, target_id: str) -> bool:
        """判断 start 是否直接或间接依赖 target。"""

        pending = [start_id]
        visited: set[str] = set()
        while pending:
            current_id = pending.pop()
            if current_id == target_id:
                return True
            if current_id in visited:
                continue
            visited.add(current_id)
            pending.extend(self.store.load(current_id).blocked_by)
        return False

    def add_dependencies(
        self,
        *,
        task_id: object,
        dependency_ids: object,
    ) -> TaskRecord:
        """整体验证后，为 pending 且未认领的任务追加依赖。"""

        normalized_task_id = validate_task_id(task_id)
        if not isinstance(dependency_ids, list):
            raise TaskValidationError("addBlockedBy 必须是任务 ID 数组")
        if not dependency_ids:
            raise TaskValidationError("addBlockedBy 至少包含一个任务 ID")
        if len(dependency_ids) > MAX_TASK_DEPENDENCIES:
            raise TaskValidationError(
                f"任务依赖不能超过 {MAX_TASK_DEPENDENCIES} 个"
            )

        normalized_dependencies = list(
            dict.fromkeys(validate_task_id(item) for item in dependency_ids)
        )

        with self._transaction_lock.acquire():
            task = self.store.load(normalized_task_id)
            if task.status != TaskStatus.PENDING or task.owner is not None:
                raise TaskValidationError(
                    "只有 pending 且尚未被认领的任务可以修改依赖"
                )

            for dependency_id in normalized_dependencies:
                if dependency_id == task.task_id:
                    raise TaskValidationError("任务不能依赖自己")
                if not self.store.exists(dependency_id):
                    raise TaskNotFoundError(f"依赖任务不存在：{dependency_id}")
                if (
                    dependency_id not in task.blocked_by
                    and self._depends_on(dependency_id, task.task_id)
                ):
                    raise TaskValidationError(
                        f"任务依赖形成环：{task.task_id} -> {dependency_id}"
                    )

            next_dependencies = tuple(
                dict.fromkeys((*task.blocked_by, *normalized_dependencies))
            )
            if next_dependencies == task.blocked_by:
                return task

            updated = task.evolved(blocked_by=next_dependencies)
            self.store.replace(updated, expected_revision=task.revision)
            return updated

    def incomplete_dependencies(self, task: TaskRecord) -> list[str]:
        """返回尚未完成或已经丢失的前置任务 ID。"""

        incomplete: list[str] = []
        for dependency_id in task.blocked_by:
            try:
                dependency = self.store.load(dependency_id)
            except (TaskNotFoundError, TaskValidationError):
                incomplete.append(dependency_id)
                continue
            if dependency.status != TaskStatus.COMPLETED:
                incomplete.append(dependency_id)
        return incomplete

    def can_start(
        self,
        task_id: object,
    ) -> bool:
        """判断任务当前快照是否可以被认领。"""

        task = self.store.load(task_id)

        return (
            task.status is TaskStatus.PENDING
            and task.owner is None
            and not self.incomplete_dependencies(task)
        )

    def _active_assignment_unlocked(
        self,
        normalized_owner: str,
    ) -> TaskRecord | None:
        """
        在已经持有事务锁时查询 owner 的当前任务。

        方法名中的 unlocked 表示：
        本方法不会自行取得事务锁，
        调用方必须已经进入事务边界。
        """

        assignments = [
            task
            for task in self.store.list_all()
            if (task.status is TaskStatus.IN_PROGRESS and task.owner == normalized_owner)
        ]

        if len(assignments) > 1:
            raise TaskValidationError(
                "任务存储违反单 owner 单任务约束："
                f"{normalized_owner} 同时持有 " + ", ".join(task.task_id for task in assignments)
            )

        if not assignments:
            return None

        return assignments[0]

    def active_assignment(
        self,
        *,
        owner: object,
    ) -> TaskRecord | None:
        """
        原子读取 owner 当前持有的进行中任务。

        该查询会取得事务锁，
        因为它将参与 Team Runtime 的工作目录决策。
        """

        normalized_owner = validate_owner(owner)
        assert normalized_owner is not None

        with self._transaction_lock.acquire():
            return self._active_assignment_unlocked(normalized_owner)

    def scan_ready_tasks(
        self,
    ) -> list[TaskRecord]:
        """
        返回当前看起来可以认领的候选任务。

        返回结果只是无锁快照，
        不代表调用方已经获得任务所有权。
        """

        return [task for task in self.list_all() if self.can_start(task.task_id)]

    def list_ready(
        self,
    ) -> list[TaskRecord]:
        """
        保留原有 Task System 接口。

        新的 Team Runtime 应优先使用
        语义更明确的 scan_ready_tasks()。
        """

        return self.scan_ready_tasks()

    def _claim_record_unlocked(
        self,
        *,
        task: TaskRecord,
        normalized_owner: str,
    ) -> TaskRecord:
        """
        在事务锁内完成一条任务的最终认领。

        调用前必须重新从 Store 读取 task，
        不能传入锁外保存的旧候选快照。
        """

        if task.status is not TaskStatus.PENDING or task.owner is not None:
            raise TaskValidationError(
                f"任务 {task.task_id} 当前为 {task.status.value}，owner={task.owner!r}，不能认领"
            )

        incomplete = self.incomplete_dependencies(task)

        if incomplete:
            raise TaskValidationError("任务仍被以下前置任务阻塞：" + ", ".join(incomplete))

        # 任务一旦显式绑定 Worktree，就必须在取得 owner 之前完成校验。
        # 绑定损坏时禁止退回默认工作区，否则两个 Agent 可能写入同一目录。
        if task.worktree is not None:
            if self._workspace_resolver is None:
                raise TaskValidationError(
                    f"任务 {task.task_id} 已绑定 Worktree {task.worktree}，"
                    "但当前 TaskService 没有配置工作区解析器"
                )
            self._workspace_resolver(task)

        updated = task.evolved(
            status=TaskStatus.IN_PROGRESS,
            owner=normalized_owner,
        )
        self.store.replace(
            updated,
            expected_revision=task.revision,
        )

        return updated

    def claim(
        self,
        *,
        task_id: object,
        owner: object,
    ) -> TaskRecord:
        """
        原子认领指定任务。

        同一个 owner 必须先完成当前任务，
        才能认领下一条任务。
        """

        normalized_task_id = validate_task_id(task_id)
        normalized_owner = validate_owner(owner)
        assert normalized_owner is not None

        with self._transaction_lock.acquire():
            active = self._active_assignment_unlocked(normalized_owner)

            if active is not None:
                raise TaskValidationError(
                    f"Agent {normalized_owner} "
                    "必须先完成当前任务 "
                    f"{active.task_id}，"
                    "才能认领下一条任务"
                )

            # 必须在事务锁内重新读取，
            # 不信任 scan_ready_tasks() 的旧快照。
            task = self.store.load(normalized_task_id)

            return self._claim_record_unlocked(
                task=task,
                normalized_owner=(normalized_owner),
            )

    def claim_next(
        self,
        *,
        owner: object,
    ) -> TaskRecord | None:
        """
        原子认领第一条稳定排序的 ready task。

        没有可认领任务时返回 None；
        owner 已持有任务时抛出明确错误。
        """

        normalized_owner = validate_owner(owner)
        assert normalized_owner is not None

        with self._transaction_lock.acquire():
            active = self._active_assignment_unlocked(normalized_owner)

            if active is not None:
                raise TaskValidationError(f"Agent {normalized_owner} 已经持有任务 {active.task_id}")

            # list_all() 按稳定 task_id 顺序返回，
            # 因此多个队友依次认领时结果可预测。
            for task in self.store.list_all():
                if task.status is not TaskStatus.PENDING or task.owner is not None:
                    continue

                incomplete = self.incomplete_dependencies(task)

                if incomplete:
                    continue

                return self._claim_record_unlocked(
                    task=task,
                    normalized_owner=(normalized_owner),
                )

            return None

    def bind_worktree(
        self,
        *,
        task_id: object,
        worktree: object,
    ) -> TaskRecord:
        """把已创建并经过校验的 Worktree 原子绑定到 pending 任务。"""

        normalized_task_id = validate_task_id(task_id)
        normalized_worktree = validate_worktree_name(worktree)
        assert normalized_worktree is not None

        with self._transaction_lock.acquire():
            task = self.store.load(normalized_task_id)
            if task.status is not TaskStatus.PENDING or task.owner is not None:
                raise TaskValidationError(
                    "只有 pending 且尚未认领的任务可以绑定 Worktree"
                )
            if task.worktree is not None:
                raise TaskValidationError(
                    f"任务 {task.task_id} 已绑定 Worktree {task.worktree}"
                )

            updated = task.evolved(worktree=normalized_worktree)
            self.store.replace(updated, expected_revision=task.revision)
            return updated

    def unbind_worktree(
        self,
        *,
        task_id: object,
        expected_worktree: object,
    ) -> TaskRecord:
        """在宿主确认清理完成后解除已完成任务的 Worktree 绑定。"""

        normalized_task_id = validate_task_id(task_id)
        normalized_worktree = validate_worktree_name(expected_worktree)
        assert normalized_worktree is not None

        with self._transaction_lock.acquire():
            task = self.store.load(normalized_task_id)
            if task.status is not TaskStatus.COMPLETED:
                raise TaskValidationError("只有 completed 任务可以解除 Worktree 绑定")
            if task.worktree != normalized_worktree:
                raise TaskValidationError(
                    f"任务 {task.task_id} 的 Worktree 已变化："
                    f"期望 {normalized_worktree}，实际 {task.worktree}"
                )

            updated = task.evolved(worktree=None)
            self.store.replace(updated, expected_revision=task.revision)
            return updated

    def resolve_task_workspace(
        self,
        task: TaskRecord,
        *,
        default_workspace: Path,
    ) -> Path:
        """解析任务工作目录；损坏的显式绑定必须失败，不得静默回退。"""

        if task.worktree is None:
            return default_workspace.resolve()
        if self._workspace_resolver is None:
            raise TaskValidationError(
                f"任务 {task.task_id} 已绑定 Worktree {task.worktree}，"
                "但当前 TaskService 没有配置工作区解析器"
            )
        return self._workspace_resolver(task).resolve()

    def release(
        self,
        *,
        task_id: object,
        owner: object,
    ) -> TaskRecord:
        """
        把当前 owner 持有的进行中任务释放回 pending。

        该操作主要用于 teammate 执行失败后的恢复。
        释放任务不代表回滚已经发生的外部副作用。
        """

        normalized_task_id = validate_task_id(
            task_id
        )
        normalized_owner = validate_owner(
            owner
        )
        assert normalized_owner is not None

        with self._transaction_lock.acquire():
            task = self.store.load(
                normalized_task_id
            )

            if (
                task.status
                is not TaskStatus.IN_PROGRESS
            ):
                raise TaskValidationError(
                    f"任务 {task.task_id} "
                    f"当前为 {task.status.value}，"
                    "不能释放"
                )

            if task.owner != normalized_owner:
                raise TaskValidationError(
                    f"任务 {task.task_id} "
                    f"属于 {task.owner}，"
                    f"当前 Agent "
                    f"{normalized_owner} 无权释放"
                )

            released = task.evolved(
                status=TaskStatus.PENDING,
                owner=None,
            )

            self.store.replace(
                released,
                expected_revision=task.revision,
            )

            return released

    def complete(
        self,
        *,
        task_id: object,
        owner: object,
    ) -> tuple[TaskRecord, list[TaskRecord]]:
        """完成自己认领的任务，并返回刚被解锁的下游任务。"""

        normalized_owner = validate_owner(owner)
        assert normalized_owner is not None

        with self._transaction_lock.acquire():
            task = self.store.load(task_id)
            if task.status != TaskStatus.IN_PROGRESS:
                raise TaskValidationError(
                    f"任务 {task.task_id} 当前为 {task.status.value}，不能完成"
                )
            if task.owner != normalized_owner:
                raise TaskValidationError(
                    f"任务 {task.task_id} 属于 {task.owner}，"
                    f"当前 Agent {normalized_owner} 无权完成"
                )

            ready_before = {candidate.task_id for candidate in self.list_ready()}
            updated = task.evolved(status=TaskStatus.COMPLETED)
            self.store.replace(updated, expected_revision=task.revision)
            newly_ready = [
                candidate
                for candidate in self.list_ready()
                if candidate.task_id not in ready_before
            ]
            return updated, newly_ready

    @staticmethod
    def render_task(task: TaskRecord) -> str:
        """把单条任务转换为模型可核对的 JSON。"""

        return json.dumps(task.to_dict(), ensure_ascii=False, indent=2)

    def render_list(self) -> str:
        """把任务板转换为简洁且稳定的文本。"""

        tasks = self.list_all()
        if not tasks:
            return "当前没有持久化任务"

        marks = {
            TaskStatus.PENDING: "[ ]",
            TaskStatus.IN_PROGRESS: "[>]",
            TaskStatus.COMPLETED: "[x]",
        }
        lines = ["持久化任务板："]
        for task in tasks:
            owner = f" owner={task.owner}" if task.owner else ""
            dependencies = (
                f" blockedBy={','.join(task.blocked_by)}"
                if task.blocked_by
                else ""
            )
            lines.append(
                f"{marks[task.status]} {task.task_id}: {task.subject} "
                f"({task.status.value}){owner}{dependencies}"
            )
        ready_ids = [task.task_id for task in self.list_ready()]
        lines.append("当前可认领：" + (", ".join(ready_ids) or "无"))
        return "\n".join(lines)
